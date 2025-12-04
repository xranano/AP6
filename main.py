import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
import cv2


# Load and preprocess image
def load_image(image_pa1th):
    """Load image and convert to grayscale"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


# Edge detection
def detect_edges(gray_image):
    """Detect edges using Sobel operator"""
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # Sobel edge detection
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)

    gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)

    # Normalize to 0-255
    edges = np.uint8(255 * gradient_magnitude / gradient_magnitude.max())
    _, edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)

    return edges



def extract_profile(edges):
    height, width = edges.shape

    # center axis
    center_x = width // 2

    # right profile points
    profile_points = []

    for y in range(height):
        # from center to right edge
        row = edges[y, center_x:]
        edge_pixels = np.where(row > 0)[0]

        if len(edge_pixels) > 0:
            # Take the rightmost edge point
            x = center_x + edge_pixels[-1]
            profile_points.append([x - center_x, y])

    if len(profile_points) == 0:
        # Fallback: search entire image
        for y in range(height):
            row = edges[y, :]
            edge_pixels = np.where(row > 0)[0]
            if len(edge_pixels) > 0:
                x = edge_pixels[-1]
                profile_points.append([x - center_x, y])

    profile_points = np.array(profile_points)


    profile_points = profile_points[profile_points[:, 1].argsort()]

    return profile_points


# Parametric approximation with spline
def approximate_curve(profile_points, smoothing=1000):

    if len(profile_points) < 4:
        return None, None

    x = profile_points[:, 0]
    y = profile_points[:, 1]

    # Create spline
    spline = UnivariateSpline(y, x, s=smoothing)

    # Generate smooth curve
    y_smooth = np.linspace(y.min(), y.max(), 500)
    x_smooth = spline(y_smooth)
    x_smooth = np.maximum(x_smooth, 0)

    return y_smooth, x_smooth


# Compute volume by revolution
def compute_volume(y_coords, radius_coords):
    # V = π * ∫ r² dy
    dy = np.diff(y_coords)
    r_squared = radius_coords[:-1] ** 2

    volume = np.pi * np.sum(r_squared * dy)

    return abs(volume)


# 3D visualization
def visualize_3d(y_coords, radius_coords):
    # Generate surface of revolution
    theta = np.linspace(0, 2 * np.pi, 100)

    # Create mesh grid
    Y, Theta = np.meshgrid(y_coords, theta)
    R = np.tile(radius_coords, (len(theta), 1))

    # Convert to Cartesian coordinates
    X = R * np.cos(Theta)
    Z = R * np.sin(Theta)

    return X, Y, Z


def process_image(image_path):

    img, gray = load_image(image_path)
    edges = detect_edges(gray)
    profile = extract_profile(edges)
    y_smooth, x_smooth = approximate_curve(profile, smoothing=2000)


    volume = compute_volume(y_smooth, x_smooth)

    # visualizations
    fig = plt.figure(figsize=(16, 10))

    # 1. Original image
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax1.set_title('Original Image')
    ax1.axis('off')

    # 2. Edge detection
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.imshow(edges, cmap='gray')
    ax2.set_title('Edge Detection')
    ax2.axis('off')

    # 3. Extracted profile
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(profile[:, 0], profile[:, 1], 'b.', alpha=0.3, label='Detected points')
    ax3.plot(x_smooth, y_smooth, 'r-', linewidth=2, label='Spline approximation')
    ax3.set_title('Profile Extraction & Approximation')
    ax3.legend()
    ax3.invert_yaxis()
    ax3.set_xlabel('Radius (pixels)')
    ax3.set_ylabel('Height (pixels)')
    ax3.grid(True, alpha=0.3)

    # 4. 3D visualization
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    X, Y, Z = visualize_3d(y_smooth, x_smooth)
    ax4.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, edgecolor='none')
    ax4.set_title('3D Reconstruction')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y (Height)')
    ax4.set_zlabel('Z')
    # Set equal aspect ratio for 3D plot
    max_range = max(x_smooth.max(), (y_smooth.max() - y_smooth.min()) / 2)
    ax4.set_box_aspect([1, (y_smooth.max() - y_smooth.min()) / (2 * max_range), 1])

    # 5. Cross-section view
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(x_smooth, y_smooth, 'r-', linewidth=2, label='Right profile')
    ax5.plot(-x_smooth, y_smooth, 'b-', linewidth=2, label='Left profile (mirrored)')
    ax5.fill_betweenx(y_smooth, -x_smooth, x_smooth, alpha=0.3)
    ax5.set_title('Cross-Section (Full Object)')
    ax5.invert_yaxis()
    ax5.set_xlabel('Radius (pixels)')
    ax5.set_ylabel('Height (pixels)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.axis('equal')

    # 6. Volume information
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    info_text = f"""
    VOLUME ANALYSIS
    ─────────────────────

    Volume: {volume:.2f} cubic pixels

    Height: {y_smooth.max() - y_smooth.min():.2f} pixels

    Max Radius: {x_smooth.max():.2f} pixels

    Method: Disk integration
    Formula: V = π∫r²dy

    Profile Points: {len(profile)}
    Spline Points: {len(y_smooth)}
    """
    ax6.text(0.1, 0.5, info_text, fontsize=11, family='monospace',
             verticalalignment='center')

    plt.tight_layout()
    plt.savefig('reconstruction_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n{'=' * 50}")
    print(f"VOLUME RECONSTRUCTION RESULTS")
    print(f"{'=' * 50}")
    print(f"Computed Volume: {volume:.2f} cubic pixels")
    print(f"Object Height: {y_smooth.max() - y_smooth.min():.2f} pixels")
    print(f"Maximum Radius: {x_smooth.max():.2f} pixels")
    print(f"Profile Points Detected: {len(profile)}")
    print(f"{'=' * 50}\n")


# Usage
if __name__ == "__main__":
    # Replace with your image path
    image_path = "egg.jpg"


    process_image(image_path)
