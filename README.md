# Audio
COSC 4361 Term Project
The end goal of this project is to be able to sort a mass amount of audio files into their corresponding genres. This would allow artists, listeners, and creators to easily access or find music that matches the mood of their desire. To complete this goal, I will be using Python through a local execution to minimise wait time it would take for cloud based services to upload and download the files.

To run the code. Open the method you would like to sort by (there are only two, Genre and Audio sort). Then create a folder in the same folder the code is in called "input_audio". This is where you will put the files you want sorted. It should work with the files directly in this folder or if they are pre-organized into subfolders as well.

For the Genre Classifier you will need to use the Terminal to run the code. It explains in the comments at the top as well as here. Open the Terminal and run these two lines seperately.
    python genre_model.py train /path/to/GTZAN/genres
    python genre_model.py sort ./input_audio ./output_sorted

Meilyn Wagner --> meijwag318 (GitHub user)
