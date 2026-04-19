from setuptools import setup

setup(
    name="simdetect",
    version="1.0.0",
    description="Image similarity comparison app",
    py_modules=["app", "backend", "utils"],
    install_requires=[
        "streamlit",
        "numpy",
        "pandas",
        "Pillow",
        "imageio",
        "scikit-image",
        "torch",
        "torchvision",
        "sewar",
        "piq",
        "lpips"
    ],
    python_requires=">=3.8",
)
