"""
Preprocess BraTS 2021 data for binary brain-tumor segmentation.

Expected archive:
    data/raw/BraTS2021/BraTS2021_Training_Data.tar

Generated files:
    data/processed/train.npz
    data/processed/val.npz
    data/processed/test.npz

Each NPZ file contains:
    images: float32 array with shape (N, 128, 128)
    masks:  uint8 array with shape (N, 128, 128)
"""

from pathlib import Path
import re
import tarfile

import nibabel as nib
import numpy as np
from skimage.transform import resize
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "BraTS2021"
    / "BraTS2021_Training_Data.tar"
)
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BraTS2021" / "patients"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Keep these settings consistent with the original experiment.
NUMBER_OF_PATIENTS = 30
IMAGE_SIZE = (128, 128)
RANDOM_STATE = 42
TUMOR_LABELS = [1, 2, 4]


def extract_selected_patients(
    archive_path: Path = ARCHIVE_PATH,
    output_dir: Path = RAW_DIR,
    number_of_patients: int = NUMBER_OF_PATIENTS,
) -> list[str]:
    """Extract FLAIR and segmentation files for the first sorted patients."""

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Dataset archive not found: {archive_path}\n"
            "Place BraTS2021_Training_Data.tar in "
            "data/raw/BraTS2021/ before running this script."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, mode="r:*") as archive:
        members = archive.getmembers()

        patient_ids = set()
        for member in members:
            match = re.search(r"BraTS2021_\d+", member.name)
            if match:
                patient_ids.add(match.group())

        selected_patients = sorted(patient_ids)[:number_of_patients]

        if len(selected_patients) < number_of_patients:
            raise ValueError(
                f"Expected {number_of_patients} patients, "
                f"but found only {len(selected_patients)} in the archive."
            )

        selected_set = set(selected_patients)

        for member in members:
            if not member.isfile():
                continue

            filename = Path(member.name).name
            patient_id = next(
                (p for p in selected_patients if filename.startswith(p)),
                None,
            )

            if patient_id is None:
                continue

            if not (
                filename.endswith("_flair.nii.gz")
                or filename.endswith("_seg.nii.gz")
            ):
                continue

            patient_dir = output_dir / patient_id
            patient_dir.mkdir(parents=True, exist_ok=True)
            destination = patient_dir / filename

            # Do not extract directory paths from the archive directly.
            if destination.exists():
                continue

            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read archive member: {member.name}")

            with source, destination.open("wb") as target:
                target.write(source.read())

    print(f"Extracted FLAIR and segmentation files for {len(selected_patients)} patients.")
    return selected_patients


def preprocess_patient(
    patient_id: str,
    patients_dir: Path = RAW_DIR,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one patient, normalize FLAIR, create binary masks, and resize slices."""

    patient_dir = patients_dir / patient_id
    flair_path = patient_dir / f"{patient_id}_flair.nii.gz"
    seg_path = patient_dir / f"{patient_id}_seg.nii.gz"

    if not flair_path.is_file() or not seg_path.is_file():
        raise FileNotFoundError(
            f"Missing FLAIR or segmentation file for patient {patient_id}: "
            f"{patient_dir}"
        )

    flair = nib.load(str(flair_path)).get_fdata().astype(np.float32)
    segmentation = nib.load(str(seg_path)).get_fdata()

    if flair.shape != segmentation.shape:
        raise ValueError(
            f"FLAIR and segmentation shapes differ for {patient_id}: "
            f"{flair.shape} vs {segmentation.shape}"
        )

    # Z-score normalization on non-zero voxels only.
    nonzero = flair > 0
    if not np.any(nonzero):
        raise ValueError(f"No non-zero FLAIR voxels found for {patient_id}.")

    mean = flair[nonzero].mean()
    std = flair[nonzero].std()
    flair[nonzero] = (flair[nonzero] - mean) / (std + 1e-8)

    # Merge tumor labels 1, 2, and 4 into one foreground class.
    mask = np.isin(segmentation, TUMOR_LABELS).astype(np.uint8)

    images = []
    masks = []

    # The original experiment processes axial slices along axis 2.
    for slice_index in range(flair.shape[2]):
        image_slice = flair[:, :, slice_index]
        mask_slice = mask[:, :, slice_index]

        # Skip slices without brain tissue.
        if not np.any(image_slice):
            continue

        image_resized = resize(
            image_slice,
            image_size,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float32)

        # Nearest-neighbor interpolation keeps the mask binary.
        mask_resized = resize(
            mask_slice,
            image_size,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint8)

        images.append(image_resized)
        masks.append(mask_resized)

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(masks, dtype=np.uint8),
    )


def prepare_dataset(
    patient_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Combine the 2D slices belonging to a list of patients."""

    all_images = []
    all_masks = []

    for patient_id in patient_ids:
        images, masks = preprocess_patient(patient_id)
        all_images.extend(images)
        all_masks.extend(masks)
        print(f"{patient_id}: {len(images)} slices")

    return (
        np.asarray(all_images, dtype=np.float32),
        np.asarray(all_masks, dtype=np.uint8),
    )


def save_dataset(
    filename: str,
    images: np.ndarray,
    masks: np.ndarray,
    output_dir: Path = PROCESSED_DIR,
) -> None:
    """Save images and masks in the same NPZ structure used by training."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    np.savez_compressed(
        output_path,
        images=images,
        masks=masks,
    )
    print(f"Saved {output_path} | images: {images.shape} | masks: {masks.shape}")


def main() -> None:
    """Run extraction, patient-level splitting, preprocessing, and saving."""

    patient_ids = extract_selected_patients()

    # Split patients, not individual slices, to avoid patient-level data leakage.
    train_patients, temporary_patients = train_test_split(
        patient_ids,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    val_patients, test_patients = train_test_split(
        temporary_patients,
        test_size=5 / 9,
        random_state=RANDOM_STATE,
    )

    print(
        "\nPatient split:"
        f"\n  Training:   {len(train_patients)}"
        f"\n  Validation: {len(val_patients)}"
        f"\n  Testing:    {len(test_patients)}"
    )

    train_images, train_masks = prepare_dataset(train_patients)
    val_images, val_masks = prepare_dataset(val_patients)
    test_images, test_masks = prepare_dataset(test_patients)

    save_dataset("train.npz", train_images, train_masks)
    save_dataset("val.npz", val_images, val_masks)
    save_dataset("test.npz", test_images, test_masks)

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
