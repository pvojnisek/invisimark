"""
InvisiMark - Robust Invisible QR Code Watermarking
"""
from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="invisimark",
    version="1.0.0",
    author="InvisiMark Contributors",
    author_email="your.email@example.com",
    description="Robust invisible QR code watermarking for images using DWT-DCT-SIFT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/invisimark",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/invisimark/issues",
        "Source": "https://github.com/yourusername/invisimark",
        "Documentation": "https://github.com/yourusername/invisimark/tree/main/docs",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Multimedia :: Graphics",
        "Topic :: Scientific/Engineering :: Image Processing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "opencv-python>=4.5.0",
        "PyWavelets>=1.1.0",
        "qrcode[pil]>=7.0",
        "pyzbar>=0.1.8",
        "scikit-image>=0.18.0",
        "matplotlib>=3.3.0",
        "PyYAML>=5.4.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.10",
            "black>=21.0",
            "flake8>=3.9",
        ],
    },
    entry_points={
        "console_scripts": [
            "invisimark=watermark_cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config/*.yaml"],
    },
    keywords=[
        "watermarking",
        "steganography",
        "qr-code",
        "image-processing",
        "dwt",
        "dct",
        "sift",
        "computer-vision",
        "robust-watermarking",
        "invisible-watermark",
    ],
    zip_safe=False,
)
