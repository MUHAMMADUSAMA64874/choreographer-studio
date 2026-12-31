"""Mood, energy and style curves measured from the recording.

Google's YAMNet (see NOTICE) supplies sound labels, and the rest is measured here.
Never derive an emotion from a file name or a video id.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

import dsp

TAG_RATE = 16000


def _acoustics(y, sr, centres):
    """Estimate chord colour, attack density and spectral contour over a moving window."""
    # Track the most prominent harmonic peaks. A simultaneous third and
    # fifth are stronger evidence than just the average pitch of a voice.
    fft = 4096
    hop = sr // 10
    freq = np.fft.rfftfreq(fft, 1/sr)
    bins = np.where((freq >= 65) & (freq < 1500))[0]
    midi = 69 + 12*np.log2(freq[bins]/440.)
    pitch = np.eye(12)[np.rint(midi).astype(int) % 12]
    pitch *= np.exp(-3*(midi - np.rint(midi))**2)[:, None]
    frames = dsp.frames(np.pad(y, fft//2), fft, hop)
    window = np.hanning(fft).astype('float32')
    bands = []
    for start in range(0, len(frames), 300):
        samples = frames[start:start+300] * window
        spectrum = np.abs(np.fft.rfft(samples, axis=-1))
        local = spectrum[:,bins]
        peaks = (local > spectrum[:, bins-1]) & (local >= spectrum[:, bins+1])
        chroma = (local**1.3 * peaks) @ pitch
        chroma /= chroma.max(axis=1, keepdims=True).clip(1e-7)
        root = chroma
        fifth = np.roll(chroma, -7, axis=1)
        def evidence(steps):
            third = np.roll(chroma, -steps, axis=1)
            return (root * third * fifth).max(axis=1)
        major, minor = evidence(4), evidence(3)
        colour = (major - minor) / (.13 + major + minor)
        rms = np.sqrt(np.mean(samples**2, axis=1))
        bright = spectrum[:,freq>2300].sum(1) / spectrum.sum(1).clip(1e-6)
        # Use the actual frequency centroid for contour across octave boundaries.
        centre = (local @ freq[bins]) / local.sum(1).clip(1e-6)
        bands.append(np.column_stack((rms, bright, colour, centre)))
    env, bright, colour, pitch_centre = np.vstack(bands).T
    times = np.arange(len(env))*hop/sr
    norm = max(.0001, float(np.percentile(env, 95)))
    audible = np.clip(env / norm, 0, 1)
    transients = np.maximum(0, np.diff(env, prepend=env[0])) / norm
    def avg(curve, radius):
        return np.interp(centres, times, gaussian_filter1d(curve, radius*sr/hop))
    density = np.clip(avg(transients, 1.)*8.5, 0, 1)
    cont = avg(pitch_centre, .65)
    slope = np.tanh(np.gradient(cont)/95) if len(cont)>1 else np.zeros_like(cont)
    return (avg(env, 1.2), avg(audible, 1.), np.clip(avg(bright, 1.3)*2.5, 0, 1),
            avg(colour*audible, 1.55)/avg(audible, 1.55).clip(.15), density, slope)


# Rows of YAMNet's class list. Its scores are small, so each group is compared with its rivals.
_GROUPS = {
    "happy": (271, 274, 247, 268), "sad": (272, 276, 275), "tender": (273, 266, 248, 241),
    "party": (269, 270, 231, 227, 258), "push": (274, 240, 235, 236, 237, 238, 242, 215, 216),
    "calm": (273, 266, 248, 241, 232), "film": (257,), "indian": (256, 255, 143, 165),
    "club": (212, 227, 231, 234, 235, 236, 237, 238, 239, 240, 242, 252, 269),
    "acoustic": (222, 224, 228, 230, 232, 241, 246, 248, 249, 259),
}
_STYLES = {
    211: "Pop", 212: "Hip-hop", 214: "Rock", 221: "R&B", 222: "Soul", 223: "Reggae", 224: "Country", 227: "Funk",
    228: "Folk", 229: "Middle Eastern", 230: "Jazz", 231: "Disco", 232: "Classical", 234: "Electronic", 235: "House",
    236: "Techno", 237: "Dubstep", 238: "Drum and bass", 240: "EDM", 241: "Ambient", 242: "Trance",
    243: "Latin", 244: "Salsa", 246: "Blues", 252: "Afrobeat", 256: "Carnatic", 257: "Bollywood",
}


def music_profile(analysis, y, sr, tags, tag_times):
    """One row a second: time, valence, energy, groove, intimacy, regional, contour, style, celebration, silence."""
    times = np.arange(0, analysis["durationSec"] + 1.0, 1.0)
    rms, power, bright, mode, transients, slope = _acoustics(y, sr, times)
    heard = len(tags) > 0
    smooth = gaussian_filter1d(np.asarray(tags, float), 1.1, axis=0, mode="nearest") if heard else np.zeros((1, 521))
    where = tag_times if heard else np.zeros(1)

    def tag(name):
        return np.interp(times, where, smooth[:, list(_GROUPS[name])].sum(axis=1))

    def unit(a):
        return np.clip(a, 0, 1)

    def track(name):
        v = np.asarray(analysis.get(name, []), float)
        return np.interp(times, np.arange(len(v)) / analysis["energySampleRate"], v) if len(v) else np.zeros_like(times)

    onset = track("onsetStrength")
    rhythm = unit(.50*transients + .32*unit(onset*2.3) + .18*bright)
    # A sound label is evidence, not a verdict. Two faint labels must not decide a mood.
    happy, sad, tender, party = tag("happy"), tag("sad"), tag("tender"), tag("party")
    push, calm = tag("push"), tag("calm")
    feel = (happy + .5*party - sad) / (.02 + happy + .5*party + sad)
    drive = (push + party - calm) / (.03 + push + party + calm)
    valence = unit(.56 + .22*feel + .30*np.clip(mode*2, -1, 1) + .10*(rhythm-.4))
    energy = unit(.10 + .27*power + .21*track("energy") + .24*rhythm + .12*bright + .10*drive)
    # Without sound labels there is no evidence of a love song, only of a quiet one.
    intimacy = unit((.58 if heard else .10) + .40*(tender - push - party) / (.06 + tender + push + party) + .55*(.80-energy))
    celebration = unit((party + push) / (.05 + party + push + tender + sad)*.62 + .30*rhythm*energy)
    rivals = np.interp(times, where, smooth[:, list(_STYLES)].max(axis=1))
    # Regional instruments and a festive performance are separate signals.
    regional = unit(np.maximum(tag("film"), .6*tag("indian")) / (.20 + rivals))
    groove = unit(.55*rhythm + .30*energy + .10*unit(party*8))
    club, acoustic = tag("club"), tag("acoustic")
    style = (club - acoustic) / (.05 + club + acoustic)
    rows = []
    for i, t in enumerate(times):
        if rms[i] < .0001 or (power[i] < .055 and rms[i] < .004):
            rows.append([float(t), .5, 0., 0., 0., 0., 0., 0., 0., 1.])
        else:
            rows.append([float(t), *(round(float(a[i]), 4) for a in
                         (valence, energy, groove, intimacy, regional, slope, style, celebration)), 0.])
    # The whole track names the style, so one drum break cannot change the label.
    mean = np.asarray(tags).mean(axis=0) if heard else np.zeros(521)
    best = max(_STYLES, key=lambda k: mean[k])
    name = _STYLES[best] if mean[best] > .03 else "Mixed" if (rms >= .0001).any() else "Quiet"
    return {"source": "neural" if heard else "acoustic", "genre": name, "curve": rows, "version": 3}
