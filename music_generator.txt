# music_generator.py
"""
Music generation pipeline (MIDI -> LSTM -> generated.mid)

Usage:
1. Put .mid/.midi files into ./midi_songs/
2. Configure parameters below if desired
3. Run: python music_generator.py
"""

import os
import random
import pickle
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.callbacks import ModelCheckpoint

# -------------------------
# Configurable parameters
# -------------------------
MIDI_FOLDER = "midi_songs"
SEQUENCE_LENGTH = 50        # input sequence length
BATCH_SIZE = 64
EPOCHS = 50                 # for quick tests set 5-20; increase for quality
MODEL_SAVE_PATH = "best_lstm_model.h5"
MAPPING_PATH = "note_mappings.pkl"
GENERATED_MIDI = "generated.mid"
TEMPERATURE = 1.0           # sampling temperature (0.5 conservative, >1 more random)
NUM_GENERATED_NOTES = 400   # how many tokens to generate

# -------------------------
# Helper functions
# -------------------------
def load_midi_notes(folder):
    """Parse all MIDI files in folder and return a list of token strings (notes, chords, rests)."""
    notes = []
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith((".mid", ".midi"))]
    if not files:
        raise FileNotFoundError(f"No MIDI files found in '{folder}'. Please add .mid files.")
    print(f"Found {len(files)} midi files. Parsing...")
    for fpath in files:
        try:
            midi = converter.parse(fpath)
        except Exception as e:
            print(f"Skipping {fpath}: parse error {e}")
            continue

        parts = instrument.partitionByInstrument(midi)
        elements_to_parse = parts.parts if parts else [midi.flat]
        for part in elements_to_parse:
            for element in part.recurse():
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))       # e.g., 'C4'
                elif isinstance(element, chord.Chord):
                    # represent chord as dot-separated string of MIDI numbers (unique token)
                    notes.append('.'.join(str(n) for n in element.normalOrder))
                elif isinstance(element, note.Rest):
                    notes.append('rest')
    print(f"Parsed total events: {len(notes)}")
    return notes

def prepare_training_sequences(notes, seq_length):
    """Create mapping and (X, y) training data from token list."""
    vocab = sorted(list(set(notes)))
    note_to_int = {n: i for i, n in enumerate(vocab)}
    int_to_note = {i: n for n, i in note_to_int.items()}

    network_input = []
    network_output = []

    for i in range(0, len(notes) - seq_length):
        seq_in = notes[i:i + seq_length]
        seq_out = notes[i + seq_length]
        network_input.append([note_to_int[token] for token in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    print(f"Total training patterns: {n_patterns}")

    # reshape and normalize X
    X = np.reshape(network_input, (n_patterns, seq_length, 1))
    n_vocab = len(vocab)
    X = X / float(n_vocab)  # normalize to 0..1
    y = to_categorical(network_output, num_classes=n_vocab)

    return X, y, note_to_int, int_to_note, n_vocab, network_input

def build_model(input_shape, n_vocab):
    """Build a simple 2-layer LSTM model."""
    model = Sequential()
    model.add(LSTM(512, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(512))
    model.add(Dense(256))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

def sample_with_temperature(preds, temperature=1.0):
    """Sample an index from a probability array with temperature."""
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-9) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate_sequence(model, raw_input_patterns, int_to_note, n_vocab, seq_length, num_generate=400, temperature=1.0):
    """Generate a sequence of tokens (notes/chords/rest) from the trained model."""
    # choose a random seed (raw integer pattern)
    start = np.random.randint(0, len(raw_input_patterns)-1)
    pattern = list(raw_input_patterns[start])  # list of integers

    generated_tokens = []
    for i in range(num_generate):
        # normalize pattern to feed model
        x_input = np.reshape([p / float(n_vocab) for p in pattern], (1, seq_length, 1))
        prediction = model.predict(x_input, verbose=0)[0]
        idx = sample_with_temperature(prediction, temperature)
        token = int_to_note[idx]
        generated_tokens.append(token)

        # update pattern
        pattern.append(idx)
        pattern = pattern[1:]
    return generated_tokens

def create_midi(prediction_output, out_file="generated.mid", quarter_length=0.5):
    """Convert token sequence (notes/chords/rest) to a MIDI file using music21."""
    offset = 0.0
    output_notes = []

    for token in prediction_output:
        if token == 'rest':
            new_rest = note.Rest()
            new_rest.offset = offset
            new_rest.quarterLength = quarter_length
            output_notes.append(new_rest)
        elif '.' in token:  # chord (dot-separated pitch integers)
            try:
                pitch_nums = [int(p) for p in token.split('.')]
                notes_in_chord = [note.Note(p) for p in pitch_nums]
            except ValueError:
                # fallback: try parsing as named pitches
                notes_in_chord = [note.Note(p) for p in token.split('.')]
            new_chord = chord.Chord(notes_in_chord)
            new_chord.offset = offset
            new_chord.quarterLength = quarter_length
            output_notes.append(new_chord)
        else:
            # single note name like 'C4'
            try:
                new_note = note.Note(token)
            except Exception:
                # fallback: if token is numeric MIDI pitch
                new_note = note.Note(int(token))
            new_note.offset = offset
            new_note.quarterLength = quarter_length
            output_notes.append(new_note)

        offset += quarter_length

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=out_file)
    print(f"Saved generated MIDI to: {out_file}")

# -------------------------
# Main pipeline
# -------------------------
def main():
    # 1. Load notes tokens
    notes = load_midi_notes(MIDI_FOLDER)

    if len(notes) <= SEQUENCE_LENGTH:
        raise ValueError("Not enough notes/events to create training sequences. "
                         "Add more MIDI files or reduce SEQUENCE_LENGTH.")

    # 2. Prepare sequences and mappings
    X, y, note_to_int, int_to_note, n_vocab, raw_integer_patterns = prepare_training_sequences(notes, SEQUENCE_LENGTH)

    # Save mappings for later use
    with open(MAPPING_PATH, 'wb') as f:
        pickle.dump({'note_to_int': note_to_int, 'int_to_note': int_to_note, 'n_vocab': n_vocab}, f)
    print(f"Saved mappings to {MAPPING_PATH}. Vocab size: {n_vocab}")

    # 3. Build or load model
    model = build_model((X.shape[1], X.shape[2]), n_vocab)
    model.summary()

    # Checkpoint to save best model
    checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='loss', verbose=1, save_best_only=True, mode='min')

    # 4. Train
    print("Starting training...")
    model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[checkpoint])

    # 5. Load best weights
    if os.path.exists(MODEL_SAVE_PATH):
        model.load_weights(MODEL_SAVE_PATH)
        print("Loaded best model weights.")

    # 6. Generate new music token sequence
    print("Generating music...")
    generated_tokens = generate_sequence(model, raw_integer_patterns, int_to_note, n_vocab,
                                         SEQUENCE_LENGTH, num_generate=NUM_GENERATED_NOTES, temperature=TEMPERATURE)

    # 7. Save generated as MIDI
    create_midi(generated_tokens, out_file=GENERATED_MIDI)

    # 8. Optional: try to convert to WAV using fluidsynth (requires system fluidsynth and soundfont)
    try:
        import subprocess
        # Try common Linux path for FluidR3 GM; adjust if you have different location
        sf2_paths = [
            "/usr/share/sounds/sf2/FluidR3_GM.sf2",
            "/usr/share/soundfonts/FluidR3_GM.sf2",
            "/usr/local/share/sounds/sf2/FluidR3_GM.sf2"
        ]
        sf2 = next((p for p in sf2_paths if os.path.exists(p)), None)
        if sf2:
            out_wav = GENERATED_MIDI.replace(".mid", ".wav")
            cmd = ["fluidsynth", "-ni", sf2, GENERATED_MIDI, "-F", out_wav, "-r", "44100"]
            print("Converting MIDI to WAV using fluidsynth...")
            subprocess.run(cmd, check=True)
            print(f"Saved WAV to {out_wav}")
        else:
            print("No soundfont (.sf2) found in default paths. If you want WAV, install fluidsynth and a .sf2 soundfont and modify script.")
    except Exception as e:
        print("Optional MIDI->WAV conversion failed or fluidsynth not installed; skipping.")
        # print(e)

if __name__ == "__main__":
    main()
