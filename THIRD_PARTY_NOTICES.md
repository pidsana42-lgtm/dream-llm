# Third-party notices

The project's original code is covered by [LICENSE](LICENSE). The reference
implementations below are credited by file and revision. Their license texts
are included with the source distribution and wheel.

| Project | Related code in Dream Subspace | Upstream source | Included license |
|---|---|---|---|
| GPTQ by Frantar et al. | `prepare_hinv` and `gptq_apply_hinv` in `quant.py`, including the blockwise Cholesky error update. This file modifies the update for standalone matrices, group quantization, and damped Cholesky retries. | [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py) | [Apache-2.0](LICENSES/GPTQ-Apache-2.0.txt) |
| AWQ by Lin et al. and MIT HAN Lab | `awq_quantize_matrix` in `quant.py`, including scale normalization. This implementation changes the search grid and scores each candidate using the calibration Hessian. | [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py) | [MIT](LICENSES/AWQ-MIT.txt) |
| Wanda by Sun et al. and CMU Locus Lab | `prune_matrix_wanda` in `wanda.py`. It applies Wanda's score in a matrix helper and accepts norms from the model's own calibration tokens. | [locuslab/wanda](https://github.com/locuslab/wanda/blob/8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6/lib/prune.py) | [MIT](LICENSES/Wanda-MIT.txt) |
