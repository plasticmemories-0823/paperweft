# Rebuild and run an independent NER reader

This path lets another team train all three readers from source and
inspect predictions without the original team's model files. It writes
only local research results. Its output carries no competition identity,
and it cannot generate a submission receipt or ZIP. The fixed audit and
production commands in [the experiment guide](EXPERIMENT.md) retain their
original checks.

## Prepare a new control

Use the [parent project's environment](../README.md) on a supported CUDA
device or CPU. Install both this directory and the original PaperWeft
source. The following PowerShell 7 commands run from the `scientific`
directory. Start with a fresh `work/` directory. For a CPU-only run, set
`$device = 'cpu'` in the first block. This selects CPU for both training
stages and for validation. Only CUDA uses temperature monitoring. The
short token example always runs on CPU.

~~~powershell
$project = (Resolve-Path ..).Path
$old = Join-Path $PWD 'work/reference'
$recipes = Join-Path $PWD 'work/controls'
$env:PYTHONPATH = "$PWD/source;$project"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$device = 'cuda'
$hardware = @('--device',$device)
if ($device -eq 'cuda') { $hardware += @('--temperature','74') }
python -B -m unittest discover -s source -p 'test_sci*.py' -v
python -B -m study.reproduce $old --variant both @hardware train --fetch
python -B -m scibranch.retrained collect $old $recipes
~~~

The control run uses the pinned public 80-paper GSAP-ERE training split and
its 10-paper labelled validation split. It downloads the required base files
over HTTPS when requested. The separate `collect` command checks the two
fresh readers against their recipes and validates the replay report digests
and F1 arithmetic before copying the four JSON files. It uses the freshly
generated controls in `entities/` and `validation/` from the new run.
Keep all generated weights private.

## Train the additional reader

~~~powershell
python -B -m scibranch.assets work/base
python -B -m scibranch.convert work/base work/encoder
python -B -m scibranch.wordpiece "$old/data" work/base work/windows
$train = @("$old/data",'work/base','work/encoder','work/windows','PROTOCOL.md',$recipes,'work/new-lock.json','work/sci')
python -B -m scibranch.train @train --device $device --freeze
python -B -m scibranch.train @train --device $device
~~~

The new lock records the training sources and controls for this run.
The learner uses the same training design as the original experiment,
including the final epoch and fixed mixture. Do not swap a checkpoint,
control file, recipe or lock between runs. Predictions can vary with the
hardware, software build and regenerated weights.

## Evaluate and predict offline

~~~powershell
$inputSet = @($old,$recipes,'work/base','work/sci','work/new-lock.json')
python -B -m scibranch.retrained validation @inputSet work/validation-only --device $device
$sample = '{"doc_id":"example","sentences":[["We","trained","Atlas","on","River","."]]}'
[IO.File]::WriteAllText("$PWD/work/example.jsonl",$sample+[char]10,[Text.UTF8Encoding]::new($false))
python -B -m scibranch.retrained tokens @inputSet work/example-output work/example.jsonl --device cpu
~~~

Validation reads the ten labelled papers from the new control run, strips
the labels before prediction and retains only aggregate metrics in
`independent-run.json`. Token inference accepts local UTF-8 JSONL with
one unique `doc_id` and a list of tokenized `sentences` per document.
It writes `local-entities.jsonl` and `independent-run.json`. It rejects
non-empty annotation fields and relations and never connects to a
competition service. Both modes mark the result as research-only, including
when numerical answers happen to match those of the original system.

## Compare against the local control

To measure both tasks after retraining, follow the paired commands in
[the experiment guide](EXPERIMENT.md) with the freshly generated
`$recipes`. Replace the scientific model directory `base` with
`work/base`, and `work/reader3671` with `work/sci`. Keep the cached
comparison on CPU. Set `--device $device` on the replay command as well.
The historical audit expects the original CUDA environment. That
audit intentionally binds the original counts. Its exact-match certification
does not transfer to a new run.
