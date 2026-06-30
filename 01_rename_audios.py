import os

files = os.listdir("audios")
for file in files:
    old_name = f"audios/{file}"
    file_number = file.split(" #")[1].split(" [")[0]
    file_name = file.split(" ｜")[0]
    new_name = f"audios/{file_number}_{file_name}.mp3"
    os.rename(old_name, new_name)


"""
This script organizes a YouTube playlist that was downloaded in MP3 format 
using yt-dlp and ffmpeg. It reads the files in the "audios" directory, extracts 
the track number and video title from the default yt-dlp filename, and renames 
each file into a cleaner, sequential format (e.g., "1_VideoTitle.mp3").
"""