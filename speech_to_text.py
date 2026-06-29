import whisper
import json
import os

model = whisper.load_model("large-v3")

audios = os.listdir("audios")

for audio in audios:
    if("_" in audio):
        number = audio.split("_")[0]
        title = audio.split("_")[1][:-4]
        result = model.transcribe(audio = f"audios/{audio}", language="hi", task="translate", word_timestamps=False)
        chunks =[]
        for segment in result["segments"]:
            chunks.append({"id": segment["id"], "number": number, "title":title, "start": segment["start"], "end": segment["end"], "text": segment["text"]})

        chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

        with open(f"jsons/{audio}.json", "w") as f:
            json.dump(chunks_with_metadata,f)


"""
This section utilizes the Whisper large-v3 model to transcribe and translate the Hindi 
audio files into English text. Because the large model requires significant computational 
resources, it is intended to run on a Google Colab TPU. Due to Colab's resource limits, 
this approach processes a single video to demonstrate the concept. The script extracts 
the track number and title from the organized filenames, transcribes the audio, and 
saves the full text alongside timestamped segments into a structured JSON file.
"""