# Simulator environment

The environment turns one ns-3 episode into a sequence of observations, actions, and rewards that a learner can use.

The [native scenario](../twt-ofdma-online-simulation.cc) exchanges observations
and actions through the [Python binding](vendor/scenario4_py_binding.cc).
[`scenario4_collect.py`](vendor/scenario4_collect.py) encodes the observations,
and [`twt_online_env.py`](twt_online_env.py) supplies the Gymnasium interface.
For one smoke-test episode after building ns-3 and its Python binding, use
[`one_episode.py`](one_episode.py). A successful episode reports a step count and
energy in its terminal JSON.

See the [code guide](../CODE-GUIDE.md) for each file’s connections and expected result.
