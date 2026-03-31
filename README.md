# PED-Blo-File-Filtering

If using the notebook file, download and place the .py file in the same directory as the notebook script

Python 3.13.7

General steps to use this program.
1. Upon running the code a window will appear, click "Load File"
2. Select your .blo file in the new windows dialog box that appears
3. The program will load the file, this can take a few seconds depending on the size of the file, the text "File loaded" will appear in the text box
4. Click "Filtering Preview" to generate a virtual brightfield of the data (this will take 15-30 seconds depending on the size of the data and the computer running the code)
5. A new window will appear which shows the virtual brightfield image on the left
6. Click any location on the virtual brightfield image to select the diffraction pattern for that location
7. Select the desired filtering methods and values (note, not all filtering methods use the filtering value but this generally applies to the size of the filter such as the radius of the gaussian filter)
8. Click "Preview" to apply the filter to the selected diffraction pattern
9. Once the file is filtered to your liking click "Filter .blo File" to process the entire file with the selected filters
10. This process can take a few minutes depending on the filtering methods, file size, and computer. A progress bar should be displayed in the terminal/notebook running the code
11. The file will be saved in the same location as the original file with added suffixes to the file name describing the filtering method(s) used and their values
