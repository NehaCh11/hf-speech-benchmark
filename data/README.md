# Data

The Voice_HF corpus is not redistributed here. Download it from

    https://github.com/panyue1998/Voice_HF

and place the openSMILE feature tables in this directory, so that it contains:

    opensmile_eGeMAPSv02_1_in.pkl
    opensmile_eGeMAPSv02_1_out.pkl
    opensmile_ComParE_2016_1_in.pkl
    opensmile_ComParE_2016_1_out.pkl

`in` is the admission recording and `out` is the discharge recording. The
suffix `1` is the elicitation task; the other tasks (`pg`, `mm`, `mlh`) are
accepted by `--task` if you have them.

To read the files from somewhere else, set `VOICEHF_DATA` to that directory:

    set VOICEHF_DATA=D:\path\to\voice_hf          # Windows
    export VOICEHF_DATA=/path/to/voice_hf         # Linux and macOS

Each pickle is a pandas DataFrame with one row per recording: the openSMILE
features, then the columns `id`, `sex` and `age`. Check it loaded correctly
with:

    python -m voicehf.data

which prints the matrix shape and the number of patients for both feature sets.
