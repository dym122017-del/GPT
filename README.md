# GPT
深度思索
#!/usr/bin/env python3
"""
短视频生成（单文件最终版，无需任何 API key）
文生视频 / 图生视频 / 提示词优化，全部在本地显卡上运行。

安装：
    pip install torch diffusers transformers accelerate sentencepiece \
        imageio imageio-ffmpeg opencv-python pillow gradio

可选环境变量：
    T2V_MODEL    默认 THUDM/CogVideoX-5b（显存小可改 THUDM/CogVideoX-2b）
    I2V_MODEL    默认 THUDM/CogVideoX-5b-I2V
    LLM_MODEL    提示词优化用的本地模型，默认 Qwen/Qwen2.5-3B-Instruct
                 （显存充足可改 Qwen/Qwen2.5-7B-Instruct，效果更好）

用法：
    python video_gen.py ui                                   # 网页界面
    python video_gen.py t2v "雨天窗台上的橘猫" --optimize     # 文生视频
    python video_gen.py i2v demo.jpg "镜头缓缓推近" --optimize # 图生视频
    python video_gen.py optimize "海边日落"                   # 只优化提示词
    python video_gen.py optimize "让画面动起来" --mode i2v
"""
import argparse
import os
import time
from pathlib import Path

# ----------------------------------------------------------------------------
# 提示词优化（本地大模型，无需联网调用 API）
# ----------------------------------------------------------------------------
T2V_SYSTEM = """You are an expert prompt engineer for text-to-video diffusion models.
Rewrite the user's idea (any language) into ONE English prompt of 80-120 words.
Cover, in flowing prose: subject and appearance, setting, concrete motion (what moves and how),
camera work (angle, movement, lens), lighting and color palette, and visual style.
Rules: describe only what is visible; no abstract words, no text or subtitles in frame;
keep one continuous shot suited to a 5-6 second clip; do not add unrelated subjects.
Output ONLY the final prompt, with no preface, no explanation and no quotes."""

I2V_SYSTEM = """You are an expert prompt engineer for image-to-video diffusion models.
The first frame is already fixed by the user's image, so DO NOT re-describe the image.
Write ONE English prompt of 40-80 words describing only how the scene comes alive:
subject motion, secondary motion (hair, cloth, water, smoke, leaves), camera movement, and pacing.
Keep it physically plausible and consistent with the user's intent.
Output ONLY the final prompt, with no preface, no explanation and no quotes."""


class PromptOptimizer:
    def __init__(self, model=None):
        self.model_name = model or os.getenv("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")

    def _run(self, system, user):
        import gc

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.bfloat16, device_map="auto"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=300, do_sample=True, temperature=0.7, top_p=0.9
            )
        result = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        # 用完立刻释放显存，留给视频模型
        del model, tok, inputs, out
        gc.collect()
        torch.cuda.empty_cache()
        return result.strip().strip('"').strip()

    def t2v(self, idea):
        """文生视频：把想法扩写成完整的画面描述。"""
        return self._run(T2V_SYSTEM, idea)

    def i2v(self, idea):
        """图生视频：只描述画面如何动起来。"""
        return self._run(I2V_SYSTEM, idea or "Make the scene come alive naturally.")


# ----------------------------------------------------------------------------
# 视频生成（CogVideoX，需要 NVIDIA 显卡）
# ----------------------------------------------------------------------------
class VideoGenerator:
    def __init__(self, output_dir="outputs"):
        self.t2v_model = os.getenv("T2V_MODEL", "THUDM/CogVideoX-5b")
        self.i2v_model = os.getenv("I2V_MODEL", "THUDM/CogVideoX-5b-I2V")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._t2v = None
        self._i2v = None

    @staticmethod
    def _prepare(pipe):
        pipe.enable_model_cpu_offload()  # 省显存
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        return pipe

    def _get_t2v(self):
        if self._t2v is None:
            import torch
            from diffusers import CogVideoXPipeline

            pipe = CogVideoXPipeline.from_pretrained(self.t2v_model, torch_dtype=torch.bfloat16)
            self._t2v = self._prepare(pipe)
        return self._t2v

    def _get_i2v(self):
        if self._i2v is None:
            import torch
            from diffusers import CogVideoXImageToVideoPipeline

            pipe = CogVideoXImageToVideoPipeline.from_pretrained(
                self.i2v_model, torch_dtype=torch.bfloat16
            )
            self._i2v = self._prepare(pipe)
        return self._i2v

    def _save(self, frames, prefix, fps):
        from diffusers.utils import export_to_video

        path = self.output_dir / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        export_to_video(frames, str(path), fps=fps)
        return str(path)

    @staticmethod
    def _generator(seed):
        import torch

        return torch.Generator("cpu").manual_seed(int(seed)) if seed is not None else None

    def text_to_video(self, prompt, num_frames=49, steps=50, guidance=6.0, seed=None, fps=8):
        frames = self._get_t2v()(
            prompt=prompt,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=self._generator(seed),
        ).frames[0]
        return self._save(frames, "t2v", fps)

    def image_to_video(self, image_path, prompt, num_frames=49, steps=50, guidance=6.0, seed=None, fps=8):
        from diffusers.utils import load_image

        frames = self._get_i2v()(
            prompt=prompt,
            image=load_image(image_path),
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=self._generator(seed),
        ).frames[0]
        return self._save(frames, "i2v", fps)


# ----------------------------------------------------------------------------
# 网页界面
# ----------------------------------------------------------------------------
def launch_ui(port=7860, share=False):
    import gradio as gr

    gen = VideoGenerator()
    opt = PromptOptimizer()

    def seed_of(v):
        return None if v is None or int(v) < 0 else int(v)

    def optimize_t2v(idea):
        if not idea.strip():
            raise gr.Error("请先输入想法")
        return opt.t2v(idea)

    def optimize_i2v(idea):
        return opt.i2v(idea)

    def run_t2v(prompt, frames, steps, guidance, seed):
        if not prompt.strip():
            raise gr.Error("提示词不能为空")
        return gen.text_to_video(prompt, int(frames), int(steps), float(guidance), seed_of(seed))

    def run_i2v(image, prompt, frames, steps, guidance, seed):
        if not image:
            raise gr.Error("请先上传图片")
        return gen.image_to_video(image, prompt, int(frames), int(steps), float(guidance), seed_of(seed))

    def params():
        frames = gr.Dropdown([25, 33, 49], value=49, label="帧数（49帧≈6秒）")
        steps = gr.Slider(10, 60, value=50, step=1, label="推理步数（越大越慢越精细）")
        guidance = gr.Slider(1, 12, value=6, step=0.5, label="提示词强度")
        seed = gr.Number(value=-1, precision=0, label="随机种子（-1 为随机）")
        return frames, steps, guidance, seed

    with gr.Blocks(title="短视频生成") as demo:
        gr.Markdown("# 短视频生成\n文生视频 · 图生视频 · 提示词优化")

        with gr.Tab("文生视频"):
            idea = gr.Textbox(label="你的想法（中文英文都行）", lines=2)
            b_opt = gr.Button("✨ 优化提示词")
            prompt = gr.Textbox(label="最终提示词（可手动修改）", lines=5)
            frames, steps, guidance, seed = params()
            b_run = gr.Button("🎬 生成视频", variant="primary")
            out = gr.Video(label="结果")
            b_opt.click(optimize_t2v, idea, prompt)
            b_run.click(run_t2v, [prompt, frames, steps, guidance, seed], out)

        with gr.Tab("图生视频"):
            img = gr.Image(type="filepath", label="上传图片")
            idea2 = gr.Textbox(label="想让画面怎么动", lines=2)
            b_opt2 = gr.Button("✨ 优化提示词")
            prompt2 = gr.Textbox(label="最终提示词（可手动修改）", lines=4)
            frames2, steps2, guidance2, seed2 = params()
            b_run2 = gr.Button("🎬 生成视频", variant="primary")
            out2 = gr.Video(label="结果")
            b_opt2.click(optimize_i2v, idea2, prompt2)
            b_run2.click(run_i2v, [img, prompt2, frames2, steps2, guidance2, seed2], out2)

    demo.queue().launch(server_name="0.0.0.0", server_port=port, share=share)


# ----------------------------------------------------------------------------
# 命令行
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="短视频生成：文生视频 / 图生视频 / 提示词优化")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--optimize", action="store_true", help="生成前先优化提示词")
        sp.add_argument("--frames", type=int, default=49)
        sp.add_argument("--steps", type=int, default=50)
        sp.add_argument("--guidance", type=float, default=6.0)
        sp.add_argument("--seed", type=int)
        sp.add_argument("--out", default="outputs")

    t = sub.add_parser("t2v", help="文生视频")
    t.add_argument("prompt")
    common(t)

    i = sub.add_parser("i2v", help="图生视频")
    i.add_argument("image")
    i.add_argument("prompt", nargs="?", default="")
    common(i)

    o = sub.add_parser("optimize", help="只优化提示词")
    o.add_argument("prompt")
    o.add_argument("--mode", choices=["t2v", "i2v"], default="t2v")

    u = sub.add_parser("ui", help="启动网页界面")
    u.add_argument("--port", type=int, default=7860)
    u.add_argument("--share", action="store_true", help="生成公网临时链接")

    a = p.parse_args()

    if a.cmd == "ui":
        launch_ui(a.port, a.share)
    elif a.cmd == "optimize":
        opt = PromptOptimizer()
        print(opt.t2v(a.prompt) if a.mode == "t2v" else opt.i2v(a.prompt))
    else:
        prompt = a.prompt
        if a.optimize:
            opt = PromptOptimizer()
            prompt = opt.t2v(prompt) if a.cmd == "t2v" else opt.i2v(prompt)
            print(f"[优化后的提示词]\n{prompt}\n")
        gen = VideoGenerator(a.out)
        kw = dict(num_frames=a.frames, steps=a.steps, guidance=a.guidance, seed=a.seed)
        path = (
            gen.text_to_video(prompt, **kw)
            if a.cmd == "t2v"
            else gen.image_to_video(a.image, prompt, **kw)
        )
        print(f"已生成：{path}")


if __name__ == "__main__":
    main()
