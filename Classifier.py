import numpy as np
import os
import soundfile as sf
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.manual_seed(42)
np.random.seed(42)

'''Audio filename template

"Modality-VocalChannel-Emotion-EmotionalIntensity-Statement-Repetition-Actor.wav"

Modality - 03 is audio-only

Vocal Channel - 01 is Speech, 02 is Song

Emotion - 01 is neutral, 02 is calm, 03 is happy, 04 is sad, 05 is angry, 06 is fearful, 07 is disgust, 08 is surprised

Emotional Intensity - 01 is normal, 02 is strong

Statement - 01 is "Kids are talking by the door", 02 is "Dogs are sitting at the door"

Repetition - 01 is 1st repeat, 02 is 2nd repeat

Actor - 01 to 24, 12 (odd no.) are male, 12 (even no.) are female'''

path = r"C:\Users\Arunima Das\Desktop\PBL\archive (4)"

class SERDataset(Dataset):
   def __init__(self, features, labels, mode):
      self.mode = mode
      features = np.array(features, dtype = 'float32')

      if features.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {features.shape}")

      self.features = torch.tensor(features, dtype = torch.float32)
      
      self.label2index = {label:index for index, label in enumerate(sorted(set(labels)))}
      self.index2label = {index:label for label, index in self.label2index.items()}

      encoded_labels = [self.label2index[label] for label in labels]
      self.labels = torch.tensor(encoded_labels, dtype=torch.long)

   def shape(self):
      return self.features.shape

   def __len__(self):
      return len(self.labels)
   
   def __getitem__(self, idx):
      if self.mode == "train":
         x = self.features[idx].clone() 

         if x.ndim == 1:
            x = x[:, None]
      
         if torch.rand(1).item() < 0.5:
            x += 0.005*torch.randn_like(x) #Adding Gaussian noise

            shift = torch.randint(-10, 10, (1, )).item() #20 = Max shift
            if shift > 0:
               x =  torch.cat([x[shift:], torch.zeros((shift, x.shape[1]))], axis = 0)
            elif shift < 0:
               x = torch.cat([torch.zeros((-shift, x.shape[1])), x[:shift]], axis = 0)
         
         return {"features": x, "label" : self.labels[idx]}
      else:
         return {"features": self.features[idx], "label" : self.labels[idx]}
   
class CNNClassifier(nn.Module):
   def __init__(self, num_labels):
      super().__init__()
      self.conv1 = nn.Conv1d(in_channels = 13, out_channels = 16 , kernel_size = 5, padding = 2, dilation = 1)
      self.conv2 = nn.Conv1d(in_channels = 16, out_channels = 32, kernel_size = 5, padding = 4, dilation = 2)
      self.conv3 = nn.Conv1d(in_channels = 32, out_channels = 64, kernel_size = 5, padding = 8, dilation = 4)
      self.bn1 = nn.BatchNorm1d(16)
      self.bn2 = nn.BatchNorm1d(32)
      self.bn3 = nn.BatchNorm1d(64)
      self.relu = nn.ReLU()
      self.drop = nn.Dropout(0.3)
      self.pool = nn.AdaptiveAvgPool1d(1)
      self.attn_linear = nn.Linear(64, 1)
      self.clf = nn.Linear(192, num_labels)
      
   def forward(self, x):
      x = x.view(x.size(0), 470, 13)
      x = x.permute(0, 2, 1)
      x = self.conv1(x)
      x = self.bn1(x)
      x = self.relu(x)
      x = self.conv2(x)
      x = self.bn2(x)
      x = self.relu(x)
      x = self.conv3(x)
      x = self.bn3(x)
      x = self.relu(x)
      x = x.permute(0, 2, 1)
      attn_scores = torch.tanh(self.attn_linear(x)) #Simple attention mechnanism
      attn_weights = torch.softmax(attn_scores, dim = 1)
      attn_output = (x*attn_weights).sum(dim = 1)
      avg = x.mean(dim=1)
      maxv = x.max(dim=1).values
      feat = torch.cat([attn_output, avg, maxv], dim = 1)
      x = self.drop(x)
      x = self.pool(x)
      x = x.squeeze(-1)
      return self.clf(feat)

def mfcc(v1, v2, mode = "train"):
   for actor_folder in os.listdir(path):
      if actor_folder == 'audio_speech_actors_01-24':
         continue
      
      v1 = []
      a_num = int(actor_folder.replace('Actor_', ''))

      if mode == "train":
         if a_num >= 19:
            break
      else:
         if a_num < 19:
            continue
   
      folder_path = os.path.join(path, actor_folder)

      for file in os.listdir(folder_path):
         file_path = os.path.join(folder_path, file)
         audio, sr = sf.read(file_path, dtype = 'float32')

         if audio.ndim > 1:
            audio = np.mean(audio, axis = 1)
         
         mfcc = librosa.feature.mfcc(y = audio, sr = sr, n_mfcc = 13)

         v1.append(mfcc.T)

      v2.extend(v1)

mfcc_vector_train = [] 
mfcc_vector_test = []
actor_vector = []
actor_vector_2 = []


def wavfeature(v3, v4, mode = "train"):
   print("Extracting detailed features - this can take some time...")
   for actor_folder in os.listdir(path):
      if actor_folder == 'audio_speech_actors_01-24':
         continue
      
      v3 = []
      a_num = int(actor_folder.replace('Actor_', ''))

      if mode == "train":
        if a_num >= 19:
            break
      else:
         if a_num < 19:
            continue
   
      folder_path = os.path.join(path, actor_folder)

      for file in os.listdir(folder_path):
         file_path = os.path.join(folder_path, file)
         audio_2, sr2 = sf.read(file_path, dtype = 'float32')

         if audio_2.ndim > 1:
            audio_2 = np.mean(audio_2, axis = 1)

         if sr2 != 16000:
            audio_2 = librosa.resample(audio_2, orig_sr = sr2, target_sr = 16000)
            sr2 = 16000

         inputs = wav_process(audio_2, sampling_rate = sr2, return_tensors = 'pt', padding = True)

         with torch.no_grad():
            outputs = wav_model(**inputs).last_hidden_state

            wav_features = outputs.mean(dim = 1).squeeze(0)
            
            v3.append(wav_features.cpu().numpy())

      v4.append(np.vstack(v3)) 

   return np.array(v4)

mfcc(actor_vector, mfcc_vector_train)
mfcc(actor_vector_2, mfcc_vector_test, mode = "test")

emotion_dict = {'01':'neutral', '02':'calm', '03':'happy', '04':'sad', '05':'angry', '06':'fearful', '07':'disgust', '08':'surpised'}

emotion_list = ['neutral']*4 + ['calm']*8 + ['happy']*8 + ['sad']*8 + ['angry']*8 + ['fearful']*8 + ['disgust']*8 + ['surprised']*8

print(emotion_list)

wav_process = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")

def saveAfterExtract(filename, v3, v4, mode):
    if os.path.exists(filename):
        print(f"Loading {filename}...")
        return np.load(filename, allow_pickle=True)
    else:
        features = wavfeature(v3, v4, mode = mode)
        np.save(filename, features)
        return features
    
wav_vector_train = saveAfterExtract("wav_vector_train.npy", [], [], "train")

#Training and Testing 

max_len = max(a.shape[0] for a in mfcc_vector_train)
mfcc_vector_train = [np.pad(a, ((0, max(0, max_len - a.shape[0])), (0, 0)), mode = 'constant') for a in mfcc_vector_train]
train_x = np.stack(mfcc_vector_train)
train_y = emotion_list*18


wav_vector_test = saveAfterExtract("wav_vector_test.npy", [], [], "test")

mfcc_vector_test = [np.pad(a[:max_len, :], ((0, max_len - min(a.shape[0], max_len)), (0, 0)), mode = 'constant') for a in mfcc_vector_test]
test_x = np.stack(mfcc_vector_test)
test_y = emotion_list*6

#Classification


mean = train_x.mean(axis = (0,1))
std = train_x.std(axis = (0,1)) + 1e-6
train_x = (train_x - mean)/std

mean_test = test_x.mean(axis = (0,1))
std_test = test_x.std(axis = (0,1)) + 1e-6
test_x = (test_x - mean_test)/std_test

train_x = train_x.reshape(1080, -1) #Adding Gaussian noise
test_x = test_x.reshape(360, -1)


train_data = SERDataset(train_x, train_y, "train")
test_data = SERDataset(test_x, test_y, "test")

labels = train_data.labels
counts = torch.bincount(labels)
weights = (counts.sum()/(counts.float().clamp(min=1))) #Inverse frequency
weights = weights/weights.mean()

train_load = DataLoader(train_data, batch_size = 15, shuffle = True)
test_load = DataLoader(test_data, batch_size = 15)

model = CNNClassifier(num_labels = 8) #Linear Classification
optimiser = optim.AdamW(model.parameters(), lr = 1e-3, weight_decay = 1e-3)
criterion = nn.CrossEntropyLoss(weight = weights, label_smoothing = 0.3)

model.train()
for epoch in range(50):
   correct = 0
   total_loss = 0
   t_labels = 0
   for batch in train_load:
      optimiser.zero_grad()
      outputs = model(batch["features"])
      loss = criterion(outputs, batch["label"])
      loss.backward()
      optimiser.step()
      total_loss += loss.item()*batch['features'].size(0)
      pred_ids = outputs.argmax(dim = 1)
      correct += (pred_ids == batch["label"]).sum().item()
      t_labels += batch['label'].size(0)
      
   print(f"Epoch {epoch+1}, Loss: {0.01*total_loss/len(train_load):.4f}, Accuracy: {100*correct/t_labels}")


model.eval()
correct = 0
test_loss = 0
with torch.no_grad():
   for batch in test_load:
      outputs_test = model(batch["features"])      
      loss = criterion(outputs_test, batch["label"])
      test_loss += loss.item()*batch['features'].size(0)
      pred_ids_test = outputs_test.argmax(dim = 1)
      correct += (pred_ids_test == batch["label"]).sum().item()

print(f"Test Accuracy: {100*correct/len(test_data)}, Loss: {0.01*test_loss/len(test_load):.4f}")



















