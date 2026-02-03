{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 医疗大模型推理脚本\n",
    "\n",
    "本脚本提供两种推理方式:\n",
    "1. **标准 Transformers 推理** - 兼容性好，直接使用\n",
    "2. **vLLM 加速推理** - 速度提升 270%+，需要额外安装 vLLM\n",
    "\n",
    "新技术点:\n",
    "- 支持 vLLM 高性能推理引擎\n",
    "- 流式输出\n",
    "- 医疗领域专用提示词"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 方式一: 标准 Transformers 推理"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer\n",
    "\n",
    "# 模型路径 (使用合并后的模型，或者直接用基座模型 + LoRA 适配器)\n",
    "model_name_or_path = 'models/qwen2.5-7b-medical-merged'  # 合并后的模型路径\n",
    "# model_name_or_path = 'Qwen2.5-7B-Instruct'  # 或使用基座模型\n",
    "\n",
    "print(\"正在加载模型...\")\n",
    "model = AutoModelForCausalLM.from_pretrained(\n",
    "    model_name_or_path,\n",
    "    torch_dtype=\"auto\",\n",
    "    device_map=\"auto\"\n",
    ")\n",
    "tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)\n",
    "print(\"模型加载完成!\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def get_stream_response(model, tokenizer, messages):\n",
    "    \"\"\"流式生成回复\"\"\"\n",
    "    text = tokenizer.apply_chat_template(\n",
    "        messages,\n",
    "        tokenize=False,\n",
    "        add_generation_prompt=True\n",
    "    )\n",
    "    \n",
    "    model_inputs = tokenizer([text], return_tensors=\"pt\").to(model.device)\n",
    "    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)\n",
    "    \n",
    "    model.generate(\n",
    "        model_inputs.input_ids,\n",
    "        max_new_tokens=1024,\n",
    "        streamer=streamer,\n",
    "        do_sample=True,\n",
    "        temperature=0.7,\n",
    "        top_p=0.9,\n",
    "    )\n",
    "\n",
    "\n",
    "def chat_transformers(model, tokenizer):\n",
    "    \"\"\"交互式对话 (Transformers版本)\"\"\"\n",
    "    # 医疗领域系统提示词\n",
    "    system_prompt = \"\"\"你是一位专业的医疗健康助手。你的职责是:\n",
    "1. 提供准确、专业的医学健康知识\n",
    "2. 帮助用户理解医学概念和症状\n",
    "3. 提供合理的健康建议\n",
    "\n",
    "重要提醒: 你提供的信息仅供参考，不能替代专业医生的诊断和治疗建议。\n",
    "对于严重症状，请建议用户及时就医。\"\"\"\n",
    "    \n",
    "    messages = [{\"role\": \"system\", \"content\": system_prompt}]\n",
    "    \n",
    "    print(\"\\n\" + \"=\"*60)\n",
    "    print(\"医疗健康助手 (输入 'exit' 退出)\")\n",
    "    print(\"=\"*60 + \"\\n\")\n",
    "    \n",
    "    while True:\n",
    "        user_input = input(\"用户> \")\n",
    "        if user_input.lower() == 'exit':\n",
    "            print(\"再见!\")\n",
    "            break\n",
    "        \n",
    "        messages.append({\"role\": \"user\", \"content\": user_input})\n",
    "        print(\"\\n助手> \", end=\"\")\n",
    "        get_stream_response(model, tokenizer, messages)\n",
    "        print(\"\\n\")\n",
    "\n",
    "# 启动对话\n",
    "chat_transformers(model, tokenizer)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 方式二: vLLM 加速推理 (可选)\n",
    "\n",
    "vLLM 是高性能 LLM 推理引擎，相比 Transformers 可获得 2-3 倍的推理速度提升。\n",
    "\n",
    "安装: `pip install vllm`"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# vLLM 加速推理 (需要先安装: pip install vllm)\n",
    "try:\n",
    "    from vllm import LLM, SamplingParams\n",
    "    \n",
    "    model_path = 'models/qwen2.5-7b-medical-merged'\n",
    "    \n",
    "    print(\"正在加载 vLLM 模型...\")\n",
    "    llm = LLM(\n",
    "        model=model_path,\n",
    "        trust_remote_code=True,\n",
    "        tensor_parallel_size=1,  # GPU数量\n",
    "        gpu_memory_utilization=0.9,\n",
    "    )\n",
    "    print(\"vLLM 模型加载完成!\")\n",
    "    \n",
    "    # 采样参数\n",
    "    sampling_params = SamplingParams(\n",
    "        temperature=0.7,\n",
    "        top_p=0.9,\n",
    "        max_tokens=1024,\n",
    "    )\n",
    "    \n",
    "    def chat_vllm(llm, sampling_params):\n",
    "        \"\"\"交互式对话 (vLLM版本)\"\"\"\n",
    "        system_prompt = \"\"\"你是一位专业的医疗健康助手。你的职责是:\n",
    "1. 提供准确、专业的医学健康知识\n",
    "2. 帮助用户理解医学概念和症状\n",
    "3. 提供合理的健康建议\n",
    "\n",
    "重要提醒: 你提供的信息仅供参考，不能替代专业医生的诊断和治疗建议。\"\"\"\n",
    "        \n",
    "        print(\"\\n\" + \"=\"*60)\n",
    "        print(\"医疗健康助手 [vLLM加速] (输入 'exit' 退出)\")\n",
    "        print(\"=\"*60 + \"\\n\")\n",
    "        \n",
    "        while True:\n",
    "            user_input = input(\"用户> \")\n",
    "            if user_input.lower() == 'exit':\n",
    "                print(\"再见!\")\n",
    "                break\n",
    "            \n",
    "            # 构造 prompt\n",
    "            prompt = f\"<|im_start|>system\\n{system_prompt}<|im_end|>\\n<|im_start|>user\\n{user_input}<|im_end|>\\n<|im_start|>assistant\\n\"\n",
    "            \n",
    "            outputs = llm.generate([prompt], sampling_params)\n",
    "            response = outputs[0].outputs[0].text\n",
    "            print(f\"\\n助手> {response}\\n\")\n",
    "    \n",
    "    # 启动 vLLM 对话\n",
    "    chat_vllm(llm, sampling_params)\n",
    "    \n",
    "except ImportError:\n",
    "    print(\"vLLM 未安装。请运行: pip install vllm\")\n",
    "    print(\"或使用上方的 Transformers 推理方式。\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 单次问答测试"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 快速测试单个问题\n",
    "test_question = \"感冒发烧应该怎么处理?\"\n",
    "\n",
    "messages = [\n",
    "    {\"role\": \"system\", \"content\": \"你是一位专业的医疗健康助手。\"},\n",
    "    {\"role\": \"user\", \"content\": test_question}\n",
    "]\n",
    "\n",
    "print(f\"问题: {test_question}\")\n",
    "print(\"\\n回答: \", end=\"\")\n",
    "get_stream_response(model, tokenizer, messages)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.15"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}
