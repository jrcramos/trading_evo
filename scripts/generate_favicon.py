"""
Generates high-precision KNN vector cluster app icons and favicons:
- web/favicon.svg
- web/favicon.png
- web/favicon.ico
"""

from pathlib import Path
from PIL import Image, ImageDraw

web_dir = Path(__file__).resolve().parent.parent / "web"

SVG_CONTENT = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="48" height="48">
  <defs>
    <linearGradient id="knnBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0E131F" />
      <stop offset="50%" stop-color="#1E1B4B" />
      <stop offset="100%" stop-color="#064E3B" />
    </linearGradient>
    <linearGradient id="knnRay1" x1="24" y1="24" x2="35" y2="14" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00F0FF" />
      <stop offset="100%" stop-color="#00E676" />
    </linearGradient>
    <linearGradient id="knnRay2" x1="24" y1="24" x2="34" y2="34" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00F0FF" />
      <stop offset="100%" stop-color="#00E676" />
    </linearGradient>
    <linearGradient id="knnRay3" x1="24" y1="24" x2="14" y2="32" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00F0FF" />
      <stop offset="100%" stop-color="#00E676" />
    </linearGradient>
    <linearGradient id="knnRay4" x1="24" y1="24" x2="13" y2="16" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00F0FF" />
      <stop offset="100%" stop-color="#00E676" />
    </linearGradient>
    <filter id="coreGlow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="2.5" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>
  </defs>

  <!-- Background tile for favicon -->
  <rect width="48" height="48" rx="11" fill="url(#knnBg)" stroke="rgba(0, 230, 118, 0.4)" stroke-width="1.2" />

  <!-- Metric Neighborhood Boundary (Distance Radius) -->
  <circle cx="24" cy="24" r="14.5" stroke="#00E676" stroke-width="1.2" stroke-dasharray="2.5 2.5" stroke-opacity="0.45" fill="#00E676" fill-opacity="0.04" />
  
  <!-- Outer Distant Non-Neighbor Points (Analog discrimination) -->
  <circle cx="41" cy="22" r="1.6" fill="#64748B" fill-opacity="0.5" />
  <circle cx="8" cy="27" r="1.6" fill="#64748B" fill-opacity="0.5" />
  <circle cx="26" cy="6" r="1.6" fill="#64748B" fill-opacity="0.5" />
  <circle cx="39" cy="40" r="1.6" fill="#64748B" fill-opacity="0.5" />

  <!-- K Nearest Neighbor Distance Vectors -->
  <line x1="24" y1="24" x2="35" y2="14" stroke="url(#knnRay1)" stroke-width="1.8" stroke-linecap="round" stroke-opacity="0.9" />
  <line x1="24" y1="24" x2="34" y2="34" stroke="url(#knnRay2)" stroke-width="1.8" stroke-linecap="round" stroke-opacity="0.9" />
  <line x1="24" y1="24" x2="14" y2="32" stroke="url(#knnRay3)" stroke-width="1.8" stroke-linecap="round" stroke-opacity="0.9" />
  <line x1="24" y1="24" x2="13" y2="16" stroke="url(#knnRay4)" stroke-width="1.8" stroke-linecap="round" stroke-opacity="0.9" />

  <!-- K Nearest Neighbor Nodes (Historical analog matches) -->
  <circle cx="35" cy="14" r="3.2" fill="#00E676" />
  <circle cx="35" cy="14" r="1.3" fill="#FFFFFF" />

  <circle cx="34" cy="34" r="3.0" fill="#00E676" />
  <circle cx="34" cy="34" r="1.2" fill="#FFFFFF" />

  <circle cx="14" cy="32" r="2.8" fill="#00E676" />
  <circle cx="14" cy="32" r="1.1" fill="#FFFFFF" />

  <circle cx="13" cy="16" r="3.0" fill="#00E676" />
  <circle cx="13" cy="16" r="1.2" fill="#FFFFFF" />

  <!-- Central Query Point x0 (Current Market State) -->
  <circle cx="24" cy="24" r="5" fill="#00F0FF" filter="url(#coreGlow)" />
  <circle cx="24" cy="24" r="2.2" fill="#FFFFFF" />
</svg>'''

def generate_icons():
    # 1. Write web/favicon.svg
    svg_path = web_dir / "favicon.svg"
    svg_path.write_text(SVG_CONTENT, encoding="utf-8")
    print(f"Written: {svg_path}")

    # 2. Render pixel-perfect PNG & ICO using PIL at 256x256 then downsample
    size = 256
    scale = size / 48.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded rectangle background
    draw.rounded_rectangle([2, 2, size - 3, size - 3], radius=int(11 * scale), fill=(14, 19, 31, 255), outline=(0, 230, 118, 140), width=int(1.5 * scale))

    # Metric distance radius circle
    center = (24 * scale, 24 * scale)
    radius = 14.5 * scale
    draw.ellipse(
        [center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius],
        outline=(0, 230, 118, 100),
        width=max(1, int(1.2 * scale))
    )

    # Distant non-neighbor points
    distant_pts = [(41, 22), (8, 27), (26, 6), (39, 40)]
    for dx, dy in distant_pts:
        r = 1.6 * scale
        draw.ellipse([dx * scale - r, dy * scale - r, dx * scale + r, dy * scale + r], fill=(100, 116, 139, 130))

    # Nearest Neighbor lines (K=4)
    neighbors = [(35, 14), (34, 34), (14, 32), (13, 16)]
    for nx, ny in neighbors:
        draw.line([center, (nx * scale, ny * scale)], fill=(0, 240, 255, 230), width=max(2, int(2.0 * scale)))

    # Neighbor nodes
    for nx, ny in neighbors:
        r = 3.2 * scale
        draw.ellipse([nx * scale - r, ny * scale - r, nx * scale + r, ny * scale + r], fill=(0, 230, 118, 255))
        core_r = 1.3 * scale
        draw.ellipse([nx * scale - core_r, ny * scale - core_r, nx * scale + core_r, ny * scale + core_r], fill=(255, 255, 255, 255))

    # Central Query Node x0
    core_glow_r = 6.0 * scale
    draw.ellipse([center[0] - core_glow_r, center[1] - core_glow_r, center[0] + core_glow_r, center[1] + core_glow_r], fill=(0, 240, 255, 200))
    core_white_r = 2.4 * scale
    draw.ellipse([center[0] - core_white_r, center[1] - core_white_r, center[0] + core_white_r, center[1] + core_white_r], fill=(255, 255, 255, 255))

    # Save PNG (64x64 for web favicon)
    png_64 = img.resize((64, 64), Image.Resampling.LANCZOS)
    png_path = web_dir / "favicon.png"
    png_64.save(png_path, format="PNG")
    print(f"Written: {png_path}")

    # Save ICO (multi-resolution 16, 32, 48)
    ico_path = web_dir / "favicon.ico"
    img.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
    print(f"Written: {ico_path}")

if __name__ == "__main__":
    generate_icons()
