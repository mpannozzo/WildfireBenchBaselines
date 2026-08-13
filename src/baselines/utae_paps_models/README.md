# Third-party model code: provenance and licenses

All code in this directory is third-party. It is vendored here rather than
installed as a dependency because that is how it arrived from
[WildfireSpreadTS](https://github.com/SebastianGer/WildfireSpreadTS).

This file is the single place where the licensing for these files is recorded;
the source files themselves carry no license headers. Every project in the
chain below is MIT licensed, and the required copyright notices are reproduced
in full at the end of this file.

## Where each file came from

| File | Immediate source | Original author |
| --- | --- | --- |
| `utae.py` | [utae-paps](https://github.com/VSainteuf/utae-paps) | Vivien Sainte Fare Garnot |
| `ltae.py` | [utae-paps](https://github.com/VSainteuf/utae-paps) | Vivien Sainte Fare Garnot |
| `positional_encoding.py` | [utae-paps](https://github.com/VSainteuf/utae-paps) | Vivien Sainte Fare Garnot |
| `convlstm.py` | [utae-paps](https://github.com/VSainteuf/utae-paps) | see chain below |

`convlstm.py` has a longer history than the other three. utae-paps did not
write it; it was copied from
[TUM-LMF/MTLCC-pytorch](https://github.com/TUM-LMF/MTLCC-pytorch), the PyTorch
port of Rußwurm & Körner's land-cover classification work, which in turn took
the ConvLSTM cell from
[ndrplz/ConvLSTM_pytorch](https://github.com/ndrplz/ConvLSTM_pytorch). The full
chain is:

    ndrplz/ConvLSTM_pytorch  ->  TUM-LMF/MTLCC-pytorch  ->  VSainteuf/utae-paps
      -> SebastianGer/WildfireSpreadTS  ->  this repository

Both intermediate projects are MIT licensed, so all three notices below apply
to `convlstm.py`.

Note that these are code-provenance records, not academic citations. The
architectures themselves should be cited to their papers: Shi et al. (2015) for
ConvLSTM, and Garnot & Landrieu (2021) for U-TAE.

## Modifications

These are not pristine copies, so the differences are listed here to keep our
edits from being attributed to the original authors. Every change is confined to
imports and docstrings: no layer, tensor shape, or default hyperparameter has
been touched, and the models compute exactly what upstream computes.

- `utae.py`, `ltae.py`: upstream's absolute imports (`from src.backbones.ltae
  import LTAE2d`) were rewritten as package-relative (`from .ltae import
  LTAE2d`) so the directory works as a self-contained package. Inherited from
  WildfireSpreadTS.
- `utae.py`: one blank line added at the top of `UTAE.forward`. Inherited from
  WildfireSpreadTS.
- `utae.py`, `convlstm.py`: the original author and license docstring headers
  were replaced with one-line summaries of what the module contains; the notices
  they carried are reproduced below instead.
- `positional_encoding.py`: byte-identical to upstream.

To confirm this, clone [utae-paps](https://github.com/VSainteuf/utae-paps) and
diff against `src/backbones/`, which is where these four files live upstream.

## License notices

### utae-paps — applies to all files in this directory

MIT License

Copyright (c) 2021 VSainteuf

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### MTLCC-pytorch — additionally applies to `convlstm.py`

MIT License

Copyright (c) 2019 Marc Rußwurm

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### ConvLSTM_pytorch — additionally applies to `convlstm.py`

MIT License

Copyright (c) 2017 Andrea Palazzi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
