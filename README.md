## Compare Docs

Compares all `.txt` files in the `texts/` folder for matching text. I used [another repo](https://github.com/hpoonawala/pdfparser) to convert PDFs into text files. 

Hashes the text document using $k$-word shingles (consecutive words). Finds runs using the sorted hashes. 

Code created using Claude Code. Goal was to improve upon `WCopyFind`. Improvements very likely possible. 


### Usage 

Tested on MacOS 14.5

Run the executable from within a directory containing a folder `texts` with all the `.txt` files

Run `conv.sh` from the `pdfparser` repo to convert a folder of PDFs into text files.

