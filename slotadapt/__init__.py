"""SlotAdapt: slot attention on DINOv2 features, trained by conditioning a frozen Stable Diffusion."""


def __getattr__(name):  # loaded on first use, so that slotadapt.train can configure torch before importing it
    if name in ("SlotAdaptPipeline", "Slots"):
        from slotadapt import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module 'slotadapt' has no attribute '{name}'")
