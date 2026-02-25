# Description

This is the code associated to the TMLR paper "Repulsive Monte Carlo On The Sphere For The Sliced Wasserstein Distance", Vladimir Petrovic, Rémi Bardenet, Agnès Desolneux. See [arxiv](https://arxiv.org/abs/2509.10166) .

# Content of the repository

This github repository contains two folders: 
- Code: contains the code used to generate the boxplot figures from the article. 
- Data: contains the pointclouds used in the various experiments. 

# How to use

The package management is handled by poetry. To get started run: 

```bash
poetry install
```

The file main.py in the Code folder can then be run with: 

```bash
poetry run python main.py
```

This code generates the boxplots from the article. The different figures can then be obtained by replacing the data set used by the desired one. Beware that for some sampling strategies the running time can be long.
