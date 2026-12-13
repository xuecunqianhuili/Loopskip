# Reference sources and attribution

The checked-out repositories are recorded at exact commits in `sources.lock.json`.
They are references, not runtime imports. Each checkout retains its original license.

- [OpenSenseNova/Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT): the XSA projection formula and final-plus-mean weighting in `loopskip/models/xsa_dit_block.py` and `loopskip/flow/losses.py` follow `looped_dit/model.py` and `looped_dit/diffusion.py`. The MIT notice is preserved in [docs/Looped-DiT-LICENSE.txt](docs/Looped-DiT-LICENSE.txt). Our single-stream action-velocity DiT is an adaptation, not the original image denoiser.
- [intuitive-robots/MoDE_Diffusion_Policy](https://github.com/intuitive-robots/MoDE_Diffusion_Policy) and [flower_vla_calvin](https://github.com/intuitive-robots/flower_vla_calvin): reference implementations of multimodal action policies. No claim of checkpoint compatibility.
- [thu-nics/TaH](https://github.com/thu-nics/TaH) and [RoyZry98/MoLe-VLA-Pytorch](https://github.com/RoyZry98/MoLe-VLA-Pytorch): references for the staged decision/distillation experimental design. The routers here use action-velocity agreement, not their original language objectives.
- [dreamzero0/dreamzero](https://github.com/dreamzero0/dreamzero): deployment reference. This framework does **not** implement DreamZero Flash decoupled video/action noise or claim an equivalent one-step distilled policy.
- [robomimic](https://github.com/ARISE-Initiative/robomimic), [robosuite](https://github.com/ARISE-Initiative/robosuite), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO): dataset and simulator interfaces. Robomimic data were obtained from the [official Hugging Face dataset](https://huggingface.co/datasets/robomimic/robomimic_datasets).
- [ManiSkill](https://github.com/haosulab/ManiSkill): optional fallback source has been cloned. A ManiSkill trajectory converter and simulator adapter have **not** been implemented or validated.

Literature novelty claims, claimed training durations, claimed task success and speedups in the source design are hypotheses, not verified facts or results of this implementation.
