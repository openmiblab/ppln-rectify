# RECTIFY analysis

To run stages from scripts:

cd to ppln folder:

```bash
cd C:\Users\MyUserName\Documents\GitHub\ppln-rectify
```

Define build folder

```bash
$data = "C:\Users\MyUserName\Documents\Data"
```

Run stage:

```bash
python -m rectify.stage_3_describe_dce --build=$data
```

To run the script and set the correct environment:

```bash
conda env create -f env.yml
conda activate rectify
python --version
python -m rectify.ppln
```

If the environment already exists, update it after changing `env.yml`:

For an environment created with the previous pip-based Torch setup, remove those pip packages once before updating:

```bash
conda activate rectify
python -m pip uninstall -y torch torchvision
conda env update --name rectify --file env.yml
conda deactivate
conda activate rectify
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
python -c "import rectify; import numpy as np; np.linalg.svd(np.ones((100, 100))); from totalsegmentator.python_api import totalsegmentator; print('TotalSegmentator import OK')"
```