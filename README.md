# myGLS
Personalized version of the Generalised Lomb-Scargle periodogram with just some plot tweaks and more input/output options. 

This is the GLS from the original repository of [GLS](https://github.com/mzechmeister/GLS) except for a few extra lines of code, I do not mean to steal or get credit for other people's work. 

**Please cite** M. Zechmeister & M. Kürster, *The generalised Lomb-Scargle periodogram. A new formalism for the floating-mean and Keplerian periodograms*, 2009, [A&A, 496, 577](https://ui.adsabs.harvard.edu/abs/2009A%26A...496..577Z) [[pdf](https://arxiv.org/pdf/0901.2573), [bibtex](https://ui.adsabs.harvard.edu/abs/2009A%26A...496..577Z/exportcitation)]

## Run the script

Activate the Conda base environment from the repository root in WSL.

```bash
conda activate base
python mygls.py --help
python mygls.py example/fake_dataset.dat -fbeg=0.001 -fend=1.00
```

The script uses NumPy and Matplotlib. The bootstrap option also needs Astropy and
tqdm. Without a data file, the script runs a demo on randomly generated data.

The input is a whitespace-delimited text file. By default the first two columns
are time and the measured value, and the third is the measurement uncertainty.
Two-column input assigns equal weights. Lines beginning with `#` are treated as
comments. Frequencies use inverse time units and periods use the same units as
the input time column.

## Command-line options

| Input option | Behavior |
| --- | --- |
| `df` | Path to the input data file. |
| `-lines T Y ERR` | Select the columns for time, measurement, and uncertainty. Column indices start at zero and default to `0 1 2`. |
| `-ldiff A B` | Use column `B` minus column `A` as the measurement. Time and uncertainty still come from the columns selected by `-lines`. |
| `-skipr N` | Skip the first `N` lines before reading the file. The default is `0`. |
| `-trades [N]` | Use the TRADES preset, equivalent to `-lines 0 1 2 -ldiff 1 4`. Enable it with `-trades` or a nonzero integer. `-trades 0` leaves the column choices as supplied. |

| Periodogram option | Behavior |
| --- | --- |
| `-fmin F`, `-fbeg F` | Set the lower frequency bound. By default it is one frequency step, or `1 / Pmax` if a maximum period is supplied. |
| `-fmax F`, `-fend F` | Set the upper frequency bound. By default it is `hifac` times the average Nyquist frequency, or `1 / Pmin` if a minimum period is supplied. |
| `-Pmin P`, `-Pbeg P` | Set the shortest period. An explicit upper frequency bound takes precedence. |
| `-Pmax P`, `-Pend P` | Set the longest period. An explicit lower frequency bound takes precedence. |
| `-ofac N` | Set the frequency oversampling factor, default `10`. The grid step is `1 / (time span × ofac)`. |
| `-hifac N` | Scale the default upper frequency bound, default `1`. The average Nyquist frequency is `Nobs / (2 × time span)`. |
| `-fast` | Use trigonometric recurrences to speed up the periodogram calculation. |
| `-norm NAME` | Choose `ZK` (default), `Scargle`, `HorneBaliunas`, `Cumming`, `wrms`, `chisq`, `lnL`, or `dlnL`. `Scargle` prompts for a known population variance. `lnL` requires measurement uncertainties. |
| `-fap P [P ...]` | Print analytic power thresholds for the requested false alarm probabilities when statistics are enabled. Pass fractions such as `0.05 0.01` for 5% and 1%. |
| `-iter N` | Run `N` passes. The first uses the original measurements and each later pass uses the residuals from the previous best-fit sinusoid. The default is one pass. |
| `-bootstrap N` | For a single pass with uncertainties, run `N` bootstrap trials. Each trial draws as many measurement and uncertainty pairs as there are observations, with replacement, and keeps the observation times fixed. Prints empirical false alarm thresholds from the distribution of maximum `ZK` power. The default is `0` (disabled). |

| Output option | Behavior |
| --- | --- |
| `-ofile FILE` | Save a text file with frequency and normalized power. |
| `-oname PREFIX` | Save the extended data files and plot PDF described below. The interactive window is hidden by default with this option. |
| `-forceshow` | Enable the interactive window when using `-oname`. |
| `-noplot` | With one pass, the plot is built without waiting for its window to close. With multiple passes, plot generation is skipped, including the PDFs from `-oname`. |
| `-nostat` | Suppress the statistical summary and analytic false alarm thresholds on the terminal. |
| `-?`, `-h`, `-help`, `--help` | Show the command-line help and exit. |

The frequency and period bounds, `ofac`, `hifac`, `fast`, `norm`, `fap`,
`ofile`, `forceshow`, `noplot`, and `nostat` also accept the two-dash form.
When both names for the same bound are supplied, a nonzero `fmin`, `fmax`,
`Pmin`, or `Pmax` takes precedence over its corresponding alias.

## Plots and saved files

The interactive figure shows the periodogram and sampling window, the data with
the best-fit sinusoid, and the residuals. The data and residuals are shown both
over time and folded on the best-fit period. In WSLg with the TkAgg backend, drag
the grip in the lower-right corner to resize the window.

The following command analyzes the supplied dataset in two passes and writes
a PDF and text files for each pass.

```bash
MPLBACKEND=Agg python mygls.py example/fake_dataset.dat -fbeg=0.001 -fend=1.00 -iter=2 -oname=fakeGLS
```

Each pass produces the following files with `-oname`:

| File | Contents |
| --- | --- |
| `PREFIX_GLS.dat` | Frequency, normalized power, and sampling-window power on the periodogram grid. |
| `PREFIX_res.dat` | Times, residuals, measurement uncertainties, model values, phases, and original values for that pass. |
| `PREFIX_win.dat` | Extended sampling window, its frequency shifted by the best-fit frequency, and its values scaled to the peak `ZK` power. |
| `PREFIX_mod.dat` | Best-fit sinusoid sampled over one period, with phase-sorted model values. |
| `PREFIX.pdf` | Figure for that pass. |

With multiple passes, the script appends `_it0`, `_it1`, and so on to the
prefix (or to the filename supplied to `-ofile`).
