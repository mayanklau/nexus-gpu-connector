from setuptools import setup, find_packages

setup(
    name="nexus-gpu-connector",
    version="0.1.0",
    description="Heterogeneous GPU cluster connector (6x A100 + 1x B300) for NEXUS-SOC training",
    author="NEXUS-SOC",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=["torch>=2.4.0"],
)
