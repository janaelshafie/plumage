"""BLIP (Li et al., 2022), the open-source captioner we benchmark against (Milestone 2, Step 5).

BLIP-base (ViT-B image encoder) was pretrained on millions of web image-text pairs and fine-tuned
on COCO captions. It never saw CUB, so this is zero-shot: we only run it, no training.
Weights: https://huggingface.co/Salesforce/blip-image-captioning-base,
downloaded by `transformers` the first time (~1 GB).
"""

import torch

BLIP_NAME = "Salesforce/blip-image-captioning-base"


def load_blip(device):
    """Returns (model, processor). Imported here so the rest of the project doesn't need `transformers`."""
    from transformers import BlipForConditionalGeneration, BlipProcessor
    processor = BlipProcessor.from_pretrained(BLIP_NAME)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_NAME).to(device).eval()
    return model, processor


@torch.no_grad()
def blip_captions(model, processor, images, device, beam_size=3, max_words=25):
    """Caption a list of PIL images. Same decoding budget as ours: beam search, at most ~max_words words.

    The processor resizes each image to BLIP's own 384x384 and normalizes it the way BLIP was trained.
    """
    inputs = processor(images=images, return_tensors="pt").to(device)
    # max_new_tokens counts BLIP's word pieces, a few more than words: leave some room.
    ids = model.generate(**inputs, num_beams=beam_size, max_new_tokens=max_words + 10)
    return processor.batch_decode(ids, skip_special_tokens=True)
