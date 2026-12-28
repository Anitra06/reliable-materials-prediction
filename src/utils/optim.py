
from collections import OrderedDict, defaultdict
from itertools import chain
from torch.optim import Optimizer
import torch
import warnings
import numpy as np

RNG_SEED = 42
torch.manual_seed(RNG_SEED)


# %%
class SWA(Optimizer):
    def __init__(self, optimizer, swa_start=None, swa_freq=None, swa_lr=None):
        r"""Implements Stochastic Weight Averaging (SWA)."""

        # PyTorch 2.x compatibility for the original SWA wrapper.
        # Initialize optimizer hooks without calling Optimizer.__init__,
        # because SWA wraps an existing optimizer and shares its parameters.
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()

        self._warned_capturable_if_run_uncaptured = True
        self._patch_step_function()

        self._auto_mode, (self.swa_start, self.swa_freq) = \
            self._check_params(self, swa_start, swa_freq)

        self.swa_lr = swa_lr
        self.minimum_mae = 1e9
        self.maximum_mae = 1e9
        self.maes = []
        self.discard_count = 0

        if self._auto_mode:
            if swa_start < 0:
                raise ValueError(f"Invalid swa_start: {swa_start}")
            if swa_freq < 1:
                raise ValueError(f"Invalid swa_freq: {swa_freq}")
        else:
            if self.swa_lr is not None:
                warnings.warn(
                    "Some of swa_start, swa_freq is None, ignoring swa_lr")
            self.swa_lr = None
            self.swa_start = None
            self.swa_freq = None

        if self.swa_lr is not None and self.swa_lr < 0:
            raise ValueError(f"Invalid SWA learning rate: {swa_lr}")

        self.optimizer = optimizer

        self.defaults = self.optimizer.defaults
        self.param_groups = self.optimizer.param_groups
        self.state = defaultdict(dict)
        self.opt_state = self.optimizer.state

        for group in self.param_groups:
            group['n_avg'] = 0
            group['step_counter'] = 0

    @staticmethod
    def _check_params(self, swa_start, swa_freq):
        params = [swa_start, swa_freq]
        params_none = [param is None for param in params]

        if not all(params_none) and any(params_none):
            warnings.warn(
                "Some of swa_start, swa_freq is None, ignoring other")

        for i, param in enumerate(params):
            if param is not None and not isinstance(param, int):
                params[i] = int(param)
                warnings.warn("Casting swa_start, swa_freq to int")

        return not any(params_none), params

    def _reset_lr_to_swa(self):
        if self.swa_lr is None:
            return

        for param_group in self.param_groups:
            if param_group['step_counter'] >= self.swa_start:
                param_group['lr'] = self.swa_lr

    def update_swa_group(self, group, reset=False, mae=None):
        r"""Updates the SWA running averages for the given parameter group."""

        if reset:
            for p in group['params']:
                param_state = self.state[p]
                param_state['swa_buffer'] = torch.zeros_like(p.data)

            for group in self.param_groups:
                group['n_avg'] = 0
                group['step_counter'] = 0

        if group["n_avg"] >= 0:
            for p in group['params']:
                param_state = self.state[p]

                if 'swa_buffer' not in param_state:
                    param_state['swa_buffer'] = torch.zeros_like(p.data)

                buf = param_state['swa_buffer']
                virtual_decay = 1 / float(group["n_avg"] + 1)
                virtual_decay = (virtual_decay)**(1/3)
                diff = (p.data - buf) * virtual_decay
                buf.add_(diff)

        group["n_avg"] += 1

    def update_swa(self, mae):
        r"""Updates the SWA running averages of all optimized parameters."""

        self.maes.append(mae)
        self.mae_avg = np.mean(self.maes)
        self.minimum_found = False

        if mae < 0.98 * self.maximum_mae:
            for group in self.param_groups:
                self.update_swa_group(group, reset=True, mae=mae)

            self.maximum_mae = mae

        if mae < self.minimum_mae:
            self.minimum_mae = mae

        if mae <= 1.01 * self.minimum_mae:
            for group in self.param_groups:
                self.update_swa_group(group, mae=mae)

            self.minimum_found = True

    def swap_swa_sgd(self):
        r"""Swaps the optimized variables and SWA buffers."""

        err_swa_buffer = False

        for group in self.param_groups:
            for p in group['params']:
                param_state = self.state[p]

                if 'swa_buffer' not in param_state:
                    err_swa_buffer = True
                    continue

                buf = param_state['swa_buffer']
                tmp = torch.empty_like(p.data)
                tmp.copy_(p.data)
                p.data.copy_(buf)
                buf.copy_(tmp)

        if err_swa_buffer:
            warnings.warn("No SWA weights to swap")

    def step(self, closure=None):
        r"""Performs a single optimization step."""

        self._reset_lr_to_swa()
        loss = self.optimizer.step(closure)

        for group in self.param_groups:
            group["step_counter"] += 1
            steps = group["step_counter"]

            if self._auto_mode:
                if steps > self.swa_start and steps % self.swa_freq == 0:
                    self.update_swa_group(group)

        return loss

    def state_dict(self):
        r"""Returns the state of SWA."""

        opt_state_dict = self.optimizer.state_dict()

        swa_state = {
            (id(k) if isinstance(k, torch.Tensor) else k): v
            for k, v in self.state.items()
        }

        opt_state = opt_state_dict["state"]
        param_groups = opt_state_dict["param_groups"]

        return {
            "opt_state": opt_state,
            "swa_state": swa_state,
            "param_groups": param_groups
        }

    def load_state_dict(self, state_dict):
        r"""Loads the state of SWA."""

        swa_state_dict = {
            "state": state_dict["swa_state"],
            "param_groups": state_dict["param_groups"]
        }

        opt_state_dict = {
            "state": state_dict["opt_state"],
            "param_groups": state_dict["param_groups"]
        }

        super(SWA, self).load_state_dict(swa_state_dict)
        self.optimizer.load_state_dict(opt_state_dict)
        self.opt_state = self.optimizer.state

    def add_param_group(self, param_group):
        r"""Adds a parameter group to the wrapped optimizer."""

        param_group['n_avg'] = 0
        param_group['step_counter'] = 0
        self.optimizer.add_param_group(param_group)

    @staticmethod
    def bn_update(loader, model, device=None):
        r"""Updates BatchNorm running statistics."""

        if not _check_bn(model):
            return

        was_training = model.training
        model.train()

        momenta = {}
        model.apply(_reset_bn)
        model.apply(lambda module: _get_momenta(module, momenta))

        n = 0

        for input in loader:
            if isinstance(input, (list, tuple)):
                input = input[0]

            b = input.size(0)
            momentum = b / float(n + b)

            for module in momenta.keys():
                module.momentum = momentum

            if device is not None:
                input = input.to(device)

            model(input)
            n += b

        model.apply(lambda module: _set_momenta(module, momenta))
        model.train(was_training)


# BatchNorm utils
def _check_bn_apply(module, flag):
    if issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm):
        flag[0] = True


def _check_bn(model):
    flag = [False]
    model.apply(lambda module: _check_bn_apply(module, flag))
    return flag[0]


def _reset_bn(module):
    if issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm):
        module.running_mean = torch.zeros_like(module.running_mean)
        module.running_var = torch.ones_like(module.running_var)


def _get_momenta(module, momenta):
    if issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm):
        momenta[module] = module.momentum


def _set_momenta(module, momenta):
    if issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm):
        module.momentum = momenta[module]
