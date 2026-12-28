# C++ quickstart

Include `<dmt/dmt.hpp>`. Engines are in `dmt::algorithms`, plans in
`dmt::plans`, and the backend choice (`dmt::Exec`) in `dmt`. To link `dmt`
into your project, see {ref}`installation <find-package>`.

## Minimal example

```cpp
#include <iostream>
#include <span>
#include <vector>

#include <dmt/dmt.hpp>

int main() {
    const float f_min    = 1200.0F;  // MHz, bottom edge of the band
    const float f_max    = 1600.0F;  // MHz, top edge of the band
    const size_t nchans  = 256;
    const size_t nsamps  = 1024;     // samples per block
    const float tsamp    = 1e-3F;    // s
    const int32_t dt_max = 128;      // largest delay trial, in samples

    // Construct once: plans the tree and allocates all working memory.
    dmt::algorithms::FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max,
                               /*dt_min=*/0, /*dt_step=*/1,
                               /*use_box_smearing=*/true, /*mode=*/"valid",
                               dmt::Exec::cpu(/*nthreads=*/4));

    const auto& plan = fdmt.get_plan();
    std::vector<float> waterfall(nchans * nsamps);     // (nchans, nsamps)
    std::vector<float> dmt_buf(plan.get_dmt_size());   // (ndms, dmt_nsamps)

    // Once per block, contiguous in time.
    fdmt.execute(waterfall, dmt_buf);
    // Row i_dm, time t: dmt_buf[i_dm * plan.get_dmt_nsamps() + t]
    // DM of each row: plan.get_dm_grid_final()
    std::cout << plan.get_dmt_ndms() << " DM trials\n";
    return 0;
}
```

- **Streaming.** In `"valid"` mode the engine keeps the history, so
  consecutive blocks give one continuous output. `reset_history()` starts a
  new stream. See [streaming](../pipeline_guide/streaming_and_history.md).
- **No allocation per call.** On the CPU `execute()` only writes the output
  buffer; on a GPU the first call with host memory also allocates device
  copies of the input and output, kept for later calls.
  `get_memory_usage()` reports what the engine holds, and
  `FDMT::estimate_memory()` gives it before construction.
- **S/N.** The output is in box-mean units by default, with a different noise
  sigma per DM trial; see
  [noise calibration](../pipeline_guide/noise_calibration.md).

## Inputs and outputs

| input | overload |
| :--- | :--- |
| float32, `(nbeams, nchans, nsamps)` row-major | `execute(std::span<const float>, std::span<float>)` |
| packed unsigned 1/2/4/8/16-bit | `execute(std::span<const uint8_t>, nbits, std::span<float>)` |

- **Output.** float32, `(nbeams, ndms, dmt_nsamps)`, `nbeams *
  plan.get_dmt_size()` floats; see {ref}`output buffers <output-buffers>`.
- **Packed input.** Each channel row is `ceil(nsamps * nbits / 8)` bytes,
  samples LSB-first within a byte. Pass ≤ 8-bit data as is: it is faster
  than converting to float.
- **Channel order.** Rows ascend in frequency and `f_min`/`f_max` are band
  edges; see {ref}`channel order <channel-order>`. For SIGPROC headers:
  `f_min = min(fch1, fch1 + (nchans - 1) * foff) - |foff| / 2`,
  `f_max = f_min + nchans * |foff|`.
- **Custom grids.** Pass a `std::vector<dmt::IndexType>` of delays or a
  `std::vector<float>` of DMs instead of `dt_max, dt_min, dt_step`.
  `dmt::plans::generate_dm_grid()` returns doubles; convert them with
  `std::vector<float> grid(dms.begin(), dms.end())`.
- **Errors.** Invalid sizes, `nbits` or configurations throw
  `std::invalid_argument`; stepper misuse throws `std::logic_error`.

```cpp
const auto row_bytes = (nsamps * 2 + 7) / 8;   // 2-bit, 4 samples per byte
std::vector<uint8_t> packed(nchans * row_bytes);
fdmt.execute(std::span<const uint8_t>(packed), /*nbits=*/2, dmt_buf);
```

## GPUs

The same class runs on a GPU with `dmt::Exec::cuda(device)` (or
`dmt::Exec::hip(device)`); GPU backends ignore `nthreads` and do their
host-side work on one thread, so pass device memory where host copies matter.
`dmt::available_backends()` lists what the build has. Host spans work on every
backend. Device memory goes through `dmt::DeviceSpan` and an optional
`dmt::Stream` (a `cudaStream_t` converts), asynchronously:

```cpp
dmt::algorithms::FDMT gpu(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1,
                          true, "valid", dmt::Exec::cuda(/*device=*/0));
gpu.execute(dmt::DeviceSpan<const float>(d_wf, nchans * nsamps),
            dmt::DeviceSpan<float>(d_dmt, gpu.get_plan().get_dmt_size()),
            stream);
cudaStreamSynchronize(stream);
```

The public headers include no CUDA header, so CPU-only and GPU builds expose
the same declarations.

## Candidate search with `FDMTBoxcar`

`FDMTBoxcar` fuses the FDMT with a boxcar search and returns candidates
instead of the DM–time plane:

```cpp
const dmt::plans::FDMTPlan plan(1200.0F, 1600.0F, 256, 1024, 1e-3F, 150);
const dmt::BoxcarConfig config{.max_boxcar = 64, .detect_thresh = 7.0F};
dmt::algorithms::FDMTBoxcar search(plan, config, /*use_box_smearing=*/true,
                                   dmt::Exec::cpu(4));

std::vector<float> block(256 * 1024);       // (nchans, nsamps), unit noise
while (read_block(block)) {                 // your reader
    // The views in res are valid until the next call.
    const auto res = search.execute(block);
    for (const dmt::RawCandidate& c : res.candidates) {
        // c.peak_sample, c.snr, c.dm, c.width, c.f_low_mhz, ...
    }
}
const auto last = search.drain();           // end of stream
```

`BoxcarConfig` is an aggregate: set the fields you need by name. A final
block shorter than `nsamps` goes in as a whole block whose first `n` samples
are data, with `search.drain(block, n)`; `FDMT::execute_tail()` and
`FDMTFFT::execute_tail()` do the same for the plain transforms. Candidate times
refer to the lower edge `f_low_mhz` of the candidate's own subband.

## Stepper

To inspect intermediate subbands, for example stopping two levels before the
root:

```cpp
fdmt.reset(waterfall, dmt_buf);          // consume one block (level 0)
fdmt.advance_until_remaining(2);         // 4 subbands left
for (size_t s = 0; s < fdmt.num_subbands(); ++s) {
    const auto sub = fdmt.view_subband(s);   // zero-copy view
}
fdmt.finalize();                         // finish to the root, into dmt_buf
```

Construct a stepping engine with `chunk_nsamps = nsamps`, and from an
`FDMTPlan` with `subband_depth` to also get the staggered subbands. See
{ref}`stepper rules <stepper-rules>`.
