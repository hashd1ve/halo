"""gpt-oss with a looped span of decoder layers (``model_type: gpt_oss_loop``): its configuration, modeling and
registration with transformers' Auto classes. The configuration and modeling modules import only torch and
transformers, so a checkpoint can ship them as remote code."""
