# Adapting the models to your data

The transfer step searches the raw files with the library you provide, builds a transfer library
from the identified precursors and their fragments, and adapts the prediction models to it. The
library step then predicts the library again with the adapted models and searches with that.

Turn the step on with `general.transfer_step_enabled`. `general.framework` selects the framework
that predicts the library and that the transfer step adapts. For `peptdeep_kontext`,
`peptdeep_kontext.adaptation` selects the adaptation:

| `general.framework` | `peptdeep_kontext.adaptation` | What the transfer step does | What the library step predicts with |
|---|---|---|---|
| `peptdeep` | not used | Finetunes the PeptDeep RT, charge and MS2 models ([transfer learning](transfer-learning.md)) | The finetuned PeptDeep models |
| `peptdeep_kontext` | `tto` | Learns a peptdeep_kontext context vector for the data while the model stays frozen (test-time optimization) | The pretrained peptdeep_kontext model with that context |
| `peptdeep_kontext` | `hybrid` | Learns the context, then finetunes the peptdeep_kontext downstream model with it | The finetuned peptdeep_kontext model with that context |

For example, this config adapts peptdeep_kontext to the data:

```yaml
general:
  transfer_step_enabled: true
  framework: peptdeep_kontext
library_prediction:
  enabled: true
peptdeep_kontext:
  adaptation: hybrid
```

## peptdeep_kontext

`general.framework: peptdeep_kontext` needs
[peptdeep_kontext](https://github.com/MannLabs/peptdeep_kontext) to be installed; alphaDIA fails
before the search if it is not. Mobility and, if enabled, the charge states are predicted with
PeptDeep; peptdeep_kontext predicts RT and MS2.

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
