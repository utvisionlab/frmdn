## Directory structure ##

Details of codes:

<pre>
 | speech_modeling/           - folder containing the speech modeling
   |- main.py/                   - main code to train
   |- model.py/                  - models
   |- DataLoader.py/             - dataloader
</pre>

<pre>
 | image_sequence/           - folder containing the image sequence
   |- trainfrmdn.py/         - main code to train
     | - models/mdrnn.py     - main class of model
</pre>

<pre>
 | density_estimation/           - folder containing the image density estimation
   |- main.py/                   - main code to train
   |- Networks/                  - models
   |- mnist_data.py/             - mnist dataset
   |- cifar10_data.py/           - cifar10 dataset
</pre>

_Note:_ 
The main part of the code development of the image sequence was from the following repository
(https://github.com/ctallec/world-models).
Only parts of the proposed model have been replaced.

_Note:_
The database parts are used from the following repository
(https://github.com/gpapamak/maf/tree/master/datasets).