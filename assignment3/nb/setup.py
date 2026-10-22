import setuptools

with open('README.md', 'r') as f:
    long_description = f.read()

setuptools.setup(
    name="naive_bayes",
    version='0.0.1',
    author="Varshini Chellapilla",
    author_email='your email',
    description="Naive Bayes (NB) classifier for text data via bags-of-words counts and Lidstone Smoothing.",
    long_description=long_description,
    long_description_content_type='text/markdown',
    packages=setuptools.find_packages(),
    python_requires='>=3.6',
    extras_requres={"dev": ["pytest", "flake8", "autopep8"]},
)