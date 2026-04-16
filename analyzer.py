import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt


class LesionSymmetryAnalyzer:
    def __init__(
        self,
        epsilon=1.0,
        sigma=1.0,
        iterations=100,
        target_size=(256, 256),
    ):
        self.epsilon = epsilon
        self.sigma = sigma
        self.iterations = iterations
        self.target_size = target_size

    def segment_and_analyze(self, image_path):
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Image not found.")

        # Preprocessing
        image = cv2.resize(image, self.target_size)
        original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Remove hair from the image
        hairless_image = self.remove_hair(image)

        # Convert to grayscale after hair removal
        gray = cv2.cvtColor(hairless_image, cv2.COLOR_BGR2GRAY)

        # Level set segmentation
        segmentation = self.level_set_segmentation(gray)

        # Find contours
        contours, _ = cv2.findContours(
            segmentation,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            raise ValueError("No contours detected.")

        contour = max(contours, key=cv2.contourArea)

        # Create mask
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [contour], -1, 255, -1)

        # Calculate center of mass
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            cx, cy = 128, 128
        else:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

        # Calculate symmetry scores
        vertical_score, horizontal_score = self.calculate_symmetry_scores(
            mask,
            cx,
            cy,
        )

        # Threshold set to 0.3 (30% difference)
        is_asymmetric = vertical_score > 0.3 or horizontal_score > 0.3

        # Visualize results
        self.visualize_analysis(
            original_rgb,
            hairless_image,
            mask,
            contour,
            cx,
            cy,
            vertical_score,
            horizontal_score,
        )

        return int(is_asymmetric), vertical_score, horizontal_score

    def remove_hair(self, image):
        """Remove hairs using black hat morphological filtering."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Create line kernel for hair detection
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))

        # Apply Black Hat operation
        # Black Hat highlights dark elements on light backgrounds,
        # such as dark hairs on skin.
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

        # Apply thresholding to identify hairs
        _, thresh = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)

        # Dilate the hair mask to ensure complete coverage
        kernel_dilate = np.ones((3, 3), np.uint8)
        hair_mask = cv2.dilate(thresh, kernel_dilate, iterations=1)

        # Create a mask for inpainting
        hair_mask = hair_mask.astype(np.uint8)

        # Apply inpainting to reconstruct the areas with hair
        result = cv2.inpaint(image, hair_mask, 5, cv2.INPAINT_TELEA)

        return result

    def level_set_segmentation(self, image):
        # Initialization using Otsu's method
        _, binary = cv2.threshold(
            image,
            0,
            1,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        phi = -self.epsilon * (0.5 - binary)

        # Calculate edge indicator function
        smoothed = gaussian_filter(image, self.sigma)
        gx, gy = np.gradient(smoothed)
        g = 1.0 / (1.0 + np.sqrt(gx**2 + gy**2)**2)

        # Level-set evolution
        dt = 0.1
        for i in range(self.iterations):
            dx, dy = np.gradient(phi)
            grad_mag = np.sqrt(dx**2 + dy**2)
            nx = dx / (grad_mag + 1e-10)
            ny = dy / (grad_mag + 1e-10)
            curvature = np.gradient(nx)[0] + np.gradient(ny)[1]
            dphi = g * (curvature + 1.0)
            phi = phi + dt * dphi

            if i % 20 == 0:
                phi = np.sign(phi) * self.epsilon

        return (phi <= 0).astype(np.uint8) * 255

    def calculate_symmetry_scores(self, mask, cx, cy):
        # Split into axes
        vertical = mask[:, :cx]
        vertical_flipped = cv2.flip(mask[:, cx:], 1)

        # Ensure both have the same dimensions without resizing
        min_width = min(vertical.shape[1], vertical_flipped.shape[1])
        if vertical.shape[1] > min_width:
            vertical = vertical[:, -min_width:]
        if vertical_flipped.shape[1] > min_width:
            vertical_flipped = vertical_flipped[:, :min_width]

        horizontal = mask[:cy, :]
        horizontal_flipped = cv2.flip(mask[cy:, :], 0)

        # Ensure both have the same dimensions without resizing
        min_height = min(horizontal.shape[0], horizontal_flipped.shape[0])
        if horizontal.shape[0] > min_height:
            horizontal = horizontal[-min_height:, :]
        if horizontal_flipped.shape[0] > min_height:
            horizontal_flipped = horizontal_flipped[:min_height, :]

        # Calculate differences
        vertical_diff = cv2.absdiff(vertical, vertical_flipped)
        horizontal_diff = cv2.absdiff(horizontal, horizontal_flipped)

        # Normalize scores - using total lesion area for normalization
        total_area = np.sum(mask) + 1e-5
        vertical_score = np.sum(vertical_diff) / total_area
        horizontal_score = np.sum(horizontal_diff) / total_area

        return vertical_score, horizontal_score

    def visualize_analysis(
        self,
        original_image,
        hairless_image,
        mask,
        contour,
        cx,
        cy,
        vertical_score,
        horizontal_score,
    ):
        plt.figure(figsize=(20, 5))

        # Original image
        plt.subplot(141)
        plt.imshow(original_image)
        plt.title('Original Image')
        plt.axis('off')

        # Hairless image
        plt.subplot(142)
        plt.imshow(cv2.cvtColor(hairless_image, cv2.COLOR_BGR2RGB))
        plt.title('Hairless Image')
        plt.axis('off')

        # Contour and axes
        image_with_contour = cv2.cvtColor(
            hairless_image,
            cv2.COLOR_BGR2RGB,
        ).copy()
        cv2.drawContours(image_with_contour, [contour], -1, (255, 0, 0), 2)
        cv2.line(image_with_contour, (cx, 0), (cx, 256), (0, 255, 0), 2)
        cv2.line(image_with_contour, (0, cy), (256, cy), (0, 255, 0), 2)

        plt.subplot(143)
        plt.imshow(image_with_contour)
        plt.title(
            f"Contour and Axes\nV:{vertical_score:.3f}, "
            f"H:{horizontal_score:.3f}"
        )
        plt.axis('off')

        # Mask
        plt.subplot(144)
        plt.imshow(mask, cmap='gray')
        plt.title('Lesion Mask')
        plt.axis('off')

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    import argparse
    import os

    # Command line arguments configuration
    parser = argparse.ArgumentParser(
        description=(
            "Analyzes skin lesion symmetry "
            "(Melanoma ABCDE Criterion A)."
        )
    )
    parser.add_argument(
        "-i",
        "--image",
        required=True,
        help="Path to the lesion image.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1.0,
        help="Epsilon parameter for Level Set.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Gaussian filter (sigma).",
    )
    parser.add_argument(
        "--iter",
        type=int,
        default=100,
        help="Number of Level Set iterations.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: The file '{args.image}' was not found.")
        exit(1)

    # Initialize the analyzer
    analyzer = LesionSymmetryAnalyzer(
        epsilon=args.epsilon,
        sigma=args.sigma,
        iterations=args.iter,
    )

    try:
        print(f"Analyzing image: {args.image}...")
        is_asymmetric, v_score, h_score = analyzer.segment_and_analyze(
            args.image
        )

        print("\n--- Analysis Results ---")
        print(f"Asymmetric Lesion: {'Yes' if is_asymmetric else 'No'}")
        print(f"Vertical Asymmetry Score:   {v_score:.3f}")
        print(f"Horizontal Asymmetry Score: {h_score:.3f}")
        print("------------------------\n")

    except Exception as e:
        print(f"Error during processing: {e}")
