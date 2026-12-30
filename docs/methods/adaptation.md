# Adapting the models to your data

The transfer step searches the raw files with the library you provide, builds a transfer library
from the identified precursors and their fragments, and adapts the prediction models to it. The
library step then predicts the library again with the adapted models and searches with that.

Turn the step on with `general.transfer_step_enabled` and choose how it adapts with
`general.adaptation_method`:

| `adaptation_method` | What the transfer step does | What the library step predicts with |
|---|---|---|
| `transfer` | Finetunes the PeptDeep RT, charge and MS2 models ([transfer learning](transfer-learning.md)) | The finetuned PeptDeep models |
| `tto` | Learns a peptdeep_kontext context vector for the data while the model stays frozen (test-time optimization) | The pretrained peptdeep_kontext model with that context |
| `hybrid` | Learns the context, then finetunes the peptdeep_kontext downstream model with it | The finetuned peptdeep_kontext model with that context |

The transfer step itself predicts its own library with `library_prediction.prediction_framework`
(`peptdeep` or `peptdeep_kontext`), so the first prediction and the adaptation method can be
combined freely.

## peptdeep_kontext

The `tto` and `hybrid` methods, and `library_prediction.prediction_framework: peptdeep_kontext`,
need [peptdeep_kontext](https://github.com/MannLabs/peptdeep_kontext) to be installed; alphaDIA
fails before the search if it is not. Mobility and, if enabled, the charge states are predicted
with PeptDeep in either case; peptdeep_kontext predicts RT and MS2.

The `peptdeep_kontext` section of the config holds the settings of both training stages, e.g.
`tto_epochs` and `transfer_learning_epochs`. The pretrained weights are downloaded to
`~/.cache/peptdeep_kontext` unless `peptdeep_kontext.model_dir` points at a directory holding a
`ContextModel` and a `ContextDownstream` model. Any setting that alphaDIA does not expose can be
set in a peptdeep_kontext pipeline config given as `peptdeep_kontext.config_path`; alphaDIA always
sets the paths, the fragment types, the context grouping, the pretrained models and the device
itself.

The transfer step writes the artifacts of the adaptation to
`<output>/transfer/peptdeep_kontext.adaptation`: the learned `context.json`, the losses of each
epoch, the resolved peptdeep_kontext configs, and, for `hybrid`, the finetuned model in
`transfer_learning/ContextDownstream`.
