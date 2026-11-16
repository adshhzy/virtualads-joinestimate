"""Public compatibility imports for callers that prepare native SIFT masks."""
if __package__:
    from .joinestimate.matching.sift_occlusions import (
        BROADCAST_REGIONS, PER_MATCH, TICKER_FALLBACK, bbox_mask, clean_match_records, frame_occlusions,
        image_size, occlusion_mask, resolve_mask_dir, valid_matches, valid_points,
    )
else:
    from joinestimate.matching.sift_occlusions import (
        BROADCAST_REGIONS, PER_MATCH, TICKER_FALLBACK, bbox_mask, clean_match_records, frame_occlusions,
        image_size, occlusion_mask, resolve_mask_dir, valid_matches, valid_points,
    )

__all__ = [
    "BROADCAST_REGIONS", "PER_MATCH", "TICKER_FALLBACK", "bbox_mask", "clean_match_records",
    "frame_occlusions", "image_size", "occlusion_mask", "resolve_mask_dir", "valid_matches", "valid_points",
]
