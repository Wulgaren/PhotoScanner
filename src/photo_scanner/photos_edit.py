"""Read and crop Apple Photos items through PhotoKit.

Crops are saved as Photos edits: the item keeps its date, albums and caption, and
"Revert to Original" undoes them. Call everything here from the main thread, since
PhotoKit delivers some results through its run loop.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

import Photos
import Quartz
from Foundation import NSURL, NSData, NSDate, NSDictionary, NSRunLoop
from PIL import Image

from photo_scanner.bar_crop import Box
from photo_scanner.photos_captions import _run_osascript

ADJUSTMENT_ID = "local.photoscanner.crop-bars"
ADJUSTMENT_VERSION = "1"
JPEG_QUALITY = 0.95
DOWNLOAD_TIMEOUT = 180.0

_SELECTION_SCRIPT = """
tell application "Photos"
    set out to ""
    repeat with m in (get selection)
        set out to out & (id of m) & linefeed
    end repeat
    return out
end tell
"""


@dataclass
class PreparedCrop:
    """A rendered crop that is waiting to be committed to Photos."""

    asset: Any
    output: Any


def selected_ids() -> list[str]:
    """Ids of the items selected in the Photos app."""
    return [line.strip() for line in _run_osascript(_SELECTION_SCRIPT).splitlines() if line.strip()]


def request_access() -> None:
    """Ask macOS for Photos access; raise if it is not granted."""
    status = _wait(
        lambda done: Photos.PHPhotoLibrary.requestAuthorizationForAccessLevel_handler_(
            Photos.PHAccessLevelReadWrite, lambda value: done(value)
        )
    )
    if status != Photos.PHAuthorizationStatusAuthorized:
        raise RuntimeError(
            "No full access to Photos. Allow your terminal app in "
            "System Settings → Privacy & Security → Photos."
        )


def fetch_assets(ids: list[str]) -> dict[str, Any]:
    """Photos items by id. Ids Photos does not know are absent."""
    found = Photos.PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
    assets = [found.objectAtIndex_(i) for i in range(found.count())]
    return {str(asset.localIdentifier()): asset for asset in assets}


def filename(asset: Any) -> str:
    resources = Photos.PHAssetResource.assetResourcesForAsset_(asset)
    if not resources:
        return str(asset.localIdentifier())
    return str(resources[0].originalFilename())


def unsupported_reason(asset: Any) -> str | None:
    """Why this item cannot be cropped here, or None when it can."""
    if asset.mediaType() != Photos.PHAssetMediaTypeImage:
        return "video"
    if asset.mediaSubtypes() & Photos.PHAssetMediaSubtypePhotoLive:
        return "Live Photo"
    if asset.playbackStyle() == Photos.PHAssetPlaybackStyleImageAnimated:
        return "animated image"
    if not asset.canPerformEditOperation_(Photos.PHAssetEditOperationContent):
        return "Photos does not allow editing it"
    return None


def load_image(asset: Any) -> Image.Image:
    """The picture as Photos shows it now, downloaded from iCloud when needed."""
    options = Photos.PHImageRequestOptions.alloc().init()
    options.setVersion_(Photos.PHImageRequestOptionsVersionCurrent)
    options.setDeliveryMode_(Photos.PHImageRequestOptionsDeliveryModeHighQualityFormat)
    options.setNetworkAccessAllowed_(True)
    data, info = _wait(
        lambda done: Photos.PHImageManager.defaultManager()
        .requestImageDataAndOrientationForAsset_options_resultHandler_(
            asset, options, lambda data, uti, orientation, info: done((data, info))
        )
    )
    if data is None:
        raise RuntimeError(_error_text((info or {}).get(Photos.PHImageErrorKey), "image unavailable"))
    upright = Quartz.CIImage.imageWithData_options_(data, _UPRIGHT)
    if upright is None:
        raise RuntimeError("unreadable image format")
    return Image.open(io.BytesIO(bytes(_jpeg(upright)))).convert("RGB")


def prepare_crop(asset: Any, box: Box, expected_size: tuple[int, int]) -> PreparedCrop:
    """Render the crop at full size. Nothing in Photos changes until commit_crops."""
    options = Photos.PHContentEditingInputRequestOptions.alloc().init()
    options.setNetworkAccessAllowed_(True)
    # Refusing earlier edits makes Photos hand over the picture with them applied.
    options.setCanHandleAdjustmentData_(lambda data: False)
    source, info = _wait(
        lambda done: asset.requestContentEditingInputWithOptions_completionHandler_(
            options, lambda source, info: done((source, info))
        )
    )
    if source is None:
        error = (info or {}).get(Photos.PHContentEditingInputErrorKey)
        raise RuntimeError(_error_text(error, "Photos did not open it for editing"))

    image = Quartz.CIImage.imageWithContentsOfURL_options_(source.fullSizeImageURL(), _UPRIGHT)
    if image is None:
        raise RuntimeError("unreadable image format")
    extent = image.extent()
    size = (round(extent.size.width), round(extent.size.height))
    if size != expected_size:
        raise RuntimeError(f"changed since the preview ({expected_size} → {size})")

    left, top, right, bottom = box
    # Core Image counts y from the bottom.
    cropped = image.imageByCroppingToRect_(
        Quartz.CGRectMake(left, size[1] - bottom, right - left, bottom - top)
    ).imageByApplyingTransform_(Quartz.CGAffineTransformMakeTranslation(-left, bottom - size[1]))

    output = Photos.PHContentEditingOutput.alloc().initWithContentEditingInput_(source)
    note = json.dumps({"crop": box, "from": size}).encode()
    output.setAdjustmentData_(
        Photos.PHAdjustmentData.alloc().initWithFormatIdentifier_formatVersion_data_(
            ADJUSTMENT_ID, ADJUSTMENT_VERSION, NSData.dataWithBytes_length_(note, len(note))
        )
    )
    target: NSURL = output.renderedContentURL()
    if not _jpeg(cropped).writeToURL_atomically_(target, True):
        raise RuntimeError("could not write the cropped picture")
    return PreparedCrop(asset, output)


def commit_crops(crops: list[PreparedCrop]) -> None:
    """Save all crops to Photos in one change, so macOS asks at most once."""

    def change() -> None:
        for crop in crops:
            request = Photos.PHAssetChangeRequest.changeRequestForAsset_(crop.asset)
            request.setContentEditingOutput_(crop.output)

    # No timeout: macOS may be waiting for the user to allow the change.
    ok, error = _wait(
        lambda done: Photos.PHPhotoLibrary.sharedPhotoLibrary().performChanges_completionHandler_(
            change, lambda ok, error: done((ok, error))
        ),
        timeout=None,
    )
    if not ok:
        raise RuntimeError(_error_text(error, "Photos refused the change"))


# Core Image rejects Python's own dict type here.
_UPRIGHT = NSDictionary.dictionaryWithDictionary_({Quartz.kCIImageApplyOrientationProperty: True})
_CONTEXT = Quartz.CIContext.context()


def _jpeg(image: Any) -> Any:
    colours = image.colorSpace()
    if colours is None or Quartz.CGColorSpaceGetModel(colours) != Quartz.kCGColorSpaceModelRGB:
        colours = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    data = _CONTEXT.JPEGRepresentationOfImage_colorSpace_options_(
        image, colours, {Quartz.kCGImageDestinationLossyCompressionQuality: JPEG_QUALITY}
    )
    if data is None:
        raise RuntimeError("could not render the picture")
    return data


def _wait(start: Callable[[Callable[[Any], None]], Any], timeout: float | None = DOWNLOAD_TIMEOUT) -> Any:
    """Run an asynchronous Photos call and return what it passes to done()."""
    results: list[Any] = []
    start(results.append)
    deadline = None if timeout is None else time.monotonic() + timeout
    while not results:
        if deadline is not None and time.monotonic() > deadline:
            raise RuntimeError("Photos did not answer in time")
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.02))
    return results[0]


def _error_text(error: Any, fallback: str) -> str:
    return str(error.localizedDescription()) if error is not None else fallback
