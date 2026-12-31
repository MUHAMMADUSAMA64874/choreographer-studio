import { describe, expect, it } from 'vitest';
import { audioFileError } from './SongPicker';

describe('audio file picker validation', () => {
  it('accepts a supported non-empty file within the size limit', () => {
    expect(audioFileError({ name: 'song.MP3', size: 1024 })).toBeNull();
    expect(audioFileError({ name: 'song.flac', size: 80 * 1024 * 1024 })).toBeNull();
  });

  it('rejects unsupported extensions, empty files and oversized files', () => {
    expect(audioFileError({ name: 'song.txt', size: 1024 })).toContain('MP3, WAV');
    expect(audioFileError({ name: 'song.wav', size: 0 })).toContain('empty');
    expect(audioFileError({ name: 'song.wav', size: 80 * 1024 * 1024 + 1 })).toContain('80 MB');
  });
});
