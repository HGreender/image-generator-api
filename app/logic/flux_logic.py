import torch

def generate_image_sync(pipe, prompt: str, seed: int = 42, steps: int = 50, guidance_scale: float = 3.5):
    """
    Синхронная функция генерации. 
    Выносится в отдельный поток, чтобы не блокировать async event loop.
    """
    if pipe is None:
        raise Exception("Model not loaded")

    generator = torch.Generator(device="cuda").manual_seed(seed)

    try:
        image = pipe(
            prompt,
            height=1024,
            width=1024,
            num_inference_steps=steps,
            max_sequence_length=512,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]
    except:
        print("Flux generation logic error")
        raise ValueError("Что-то пошло не так, кек")

    return image
