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
... conda activate rectify
... python --version
... python -m rectify.ppln
```