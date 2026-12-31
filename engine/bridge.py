"""Glue between the Web Worker and studio.py. The only file that knows about JavaScript."""
import numpy as np
from pyodide.ffi import to_js

import studio


def _array(value):
    return np.asarray(value.to_py())


def _tagger(run):
    async def tag(wave, starts):
        return _array(await run(to_js(wave), to_js(starts))).reshape(-1, 521)
    return tag


def _sampler(run):
    async def sample(noise, cond):
        return _array(await run(to_js(noise.ravel()), to_js(cond.ravel()))).reshape(noise.shape)
    return sample


async def analyze(samples, tag):
    return await studio.analyze(_array(samples), _tagger(tag))


async def dance(song, request, sample, ask, library):
    steps = None if library is None else _array(library)
    return to_js(await studio.dance(song, request, _sampler(sample), ask, steps))


async def from_video(song, frames, fps, seed):
    return to_js(await studio.from_video(song, frames, fps, seed))


manual_grid = studio.manual_grid


def check(data, roots, rotations):
    studio.check(data, _array(roots), _array(rotations))
