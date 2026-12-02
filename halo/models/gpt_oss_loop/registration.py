"""Registers ``gpt_oss_loop`` with transformers' Auto classes at import."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig
from halo.models.gpt_oss_loop.modeling_gpt_oss_loop import GptOssLoopForCausalLM, GptOssLoopModel

AutoConfig.register(GptOssLoopConfig.model_type, GptOssLoopConfig, exist_ok=True)
AutoModel.register(GptOssLoopConfig, GptOssLoopModel, exist_ok=True)
AutoModelForCausalLM.register(GptOssLoopConfig, GptOssLoopForCausalLM, exist_ok=True)
