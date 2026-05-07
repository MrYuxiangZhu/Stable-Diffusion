#!/usr/bin/env python3
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer


def validate_size(height: int, width: int) -> None:
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError("height and width must both be multiples of 8.")
    if height < 512 or width < 512:
        print("Warning: image sizes smaller than 512 may reduce output quality.")


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def load_models(
    model_id: str, device: str, dtype: torch.dtype
) -> tuple[CLIPTokenizer, CLIPTextModel, AutoencoderKL, UNet2DConditionModel, DDIMScheduler]:
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        torch_dtype=dtype,
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        model_id,
        subfolder="vae",
        torch_dtype=dtype,
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        model_id,
        subfolder="unet",
        torch_dtype=dtype,
    ).to(device)
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")

    if device == "cuda":
        vae.enable_slicing()

    return tokenizer, text_encoder, vae, unet, scheduler


def encode_prompt(
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    prompt: str,
    negative_prompt: str,
    num_images: int,
    device: str,
    do_classifier_free_guidance: bool,
) -> torch.Tensor:
    prompts = [prompt] * num_images
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    prompt_embeds = text_encoder(text_inputs.input_ids.to(device))[0]

    if not do_classifier_free_guidance:
        return prompt_embeds

    negative_prompts = [negative_prompt] * num_images
    negative_inputs = tokenizer(
        negative_prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    negative_embeds = text_encoder(negative_inputs.input_ids.to(device))[0]
    return torch.cat([negative_embeds, prompt_embeds], dim=0)


def prepare_latents(
    unet: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    num_images: int,
    height: int,
    width: int,
    dtype: torch.dtype,
    device: str,
    generator: torch.Generator,
) -> torch.Tensor:
    latent_height = height // 8
    latent_width = width // 8
    latents = torch.randn(
        (num_images, unet.config.in_channels, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    return latents * scheduler.init_noise_sigma


def run_denoising_loop(
    unet: UNet2DConditionModel,
    scheduler: DDIMScheduler,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    do_classifier_free_guidance = guidance_scale > 1.0

    for timestep in scheduler.timesteps:
        latent_model_input = (
            torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        )
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)

        noise_pred = unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=prompt_embeds,
        ).sample

        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    return latents


def decode_latents(vae: AutoencoderKL, latents: torch.Tensor) -> list[Image.Image]:
    latents = latents / vae.config.scaling_factor
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.detach().cpu().permute(0, 2, 3, 1).float().numpy()

    images = []
    for image_array in image:
        pil_image = Image.fromarray((image_array * 255).round().astype("uint8"))
        images.append(pil_image)
    return images


def main() -> None:
    model_id = "CompVis/stable-diffusion-v1-4"
    prompt = "a photo of an astronaut riding a horse on mars"
    negative_prompt = "blurry, low quality, distorted, deformed"
    height = 512
    width = 512
    steps = 30
    guidance_scale = 7.5
    num_images = 1
    seed = 1
    output_dir = "outputs"

    validate_size(height, width)

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    device, dtype = get_device_and_dtype()
    generator = torch.Generator(device=device).manual_seed(seed)

    tokenizer, text_encoder, vae, unet, scheduler = load_models(
        model_id, device, dtype
    )
    scheduler.set_timesteps(steps, device=device)

    do_classifier_free_guidance = guidance_scale > 1.0
    prompt_embeds = encode_prompt(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_images=num_images,
        device=device,
        do_classifier_free_guidance=do_classifier_free_guidance,
    )
    latents = prepare_latents(
        unet=unet,
        scheduler=scheduler,
        num_images=num_images,
        height=height,
        width=width,
        dtype=dtype,
        device=device,
        generator=generator,
    )

    with torch.inference_mode():
        latents = run_denoising_loop(
            unet=unet,
            scheduler=scheduler,
            latents=latents,
            prompt_embeds=prompt_embeds,
            guidance_scale=guidance_scale,
        )
        images = decode_latents(vae, latents)

    for index, image in enumerate(images, start=1):
        image_path = output_dir_path / f"generated_{index:02d}.png"
        image.save(image_path)
        print(f"Saved image to: {image_path}")


if __name__ == "__main__":
    main()
