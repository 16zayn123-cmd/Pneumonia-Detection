import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, dataset
from PIL import Image
from torchvision import transforms, models  # git push consider v2
from sklearn.metrics import accuracy_score
from pathlib import Path
import matplotlib.pyplot as plt

data_path = Path('chest_xray')
train_path = data_path / 'train'
test_path = data_path / 'test'
val_path = data_path / 'val'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
class PNEUMONIA(Dataset):
  def __init__(self,root_dir,transform=None):
      self.root_dir = root_dir
      self.transforms = transform
      self.image_paths = []
      self.labels = []
      class_mapping={'NORMAL':0,'PNEUMONIA':1}

      for name in os.listdir(root_dir):
         image_names= os.listdir(os.path.join(root_dir, name))
         for image_name in image_names:
             self.image_paths.append(os.path.join(root_dir, name, image_name))
             self.labels.append(class_mapping[name])

  def __len__(self):
      return len(self.labels)

  def __getitem__(self,index):
      img_path = self.image_paths[index]
      label = self.labels[index]
      image = Image.open(img_path).convert('RGB')
      if self.transforms:
          image = self.transforms(image)
      return image,label

      #for image_path in self.image_paths:
          #path=Path(image_path)
          #parent_name = path.parent.name
          #self.labels.append(parent_name)
name_transform = transforms.Compose([
transforms.Resize((256,256)),
transforms.CenterCrop(224),
transforms.ToTensor(),
transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225]),])

train_path=PNEUMONIA(train_path,transform=name_transform)
test_path=PNEUMONIA(test_path,transform=name_transform)
val_path=PNEUMONIA(val_path,transform=name_transform)

# don't need to shuffle test and val dataloader
train_dataloader = DataLoader(train_path,batch_size=32,shuffle=True,num_workers=0)
test_dataloader = DataLoader(test_path,batch_size=32,shuffle=False,num_workers=0)
val_dataloader = DataLoader(val_path,batch_size=32,shuffle=False,num_workers=0)

# Display image and label.
train_features, train_labels = next(iter(train_dataloader))
#print(f"Feature batch shape: {train_features.size()}")
#print(f"Labels batch shape: {train_labels.size()}")
#img = train_features[0].squeeze()
#label = train_labels[0]
#img_lib = img.permute(1, 2, 0)
#plt.imshow(img_lib, cmap="gray")
#plt .show()
#print(f"Label: {label}")

#print(list(models.ResNet18_Weights))

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
# find modal class
num_classes = 2
model.fc = nn.Linear(in_features=model.fc.in_features, out_features=num_classes)
model = model.to(device)

optimizer = optim.Adam(params=model.parameters(), lr=0.0001)
loss_fn = nn.CrossEntropyLoss()

best_val_los = float('inf')
#patience = 5
#count = 0 next proj

epochs = 10
#run_loss = 0
epoch_number = 0

# training
for epoch in range(epochs):
    print(f'Epoch {epoch+1}')
    model.train()
    train_loss,train_acc = 0,0
    train_correct,train_samples = 0,0

    for batch, (X,y) in enumerate(train_dataloader):
        X, y = X.to(device), y.to(device)

        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1),dim=1)
        train_correct += (y_pred_class == y).sum().item()
        train_samples += len(y)

    train_loss = train_loss/len(train_dataloader)
    train_acc = train_correct/train_samples

    model.eval()
    val_loss, val_acc = 0, 0
    val_correct,val_samples = 0,0

    with torch.inference_mode():
        for batch, (X, y) in enumerate(val_dataloader):
            X, y = X.to(device), y.to(device)
            y_val_pred = model(X)
            loss_val = loss_fn(y_val_pred, y)
            val_loss += loss_val.item()

            val_pred_labels = torch.argmax(y_val_pred, dim=1)
            val_correct += (val_pred_labels == y).sum().item()
            val_samples += len(y)

        val_loss = val_loss / len(val_dataloader)
        val_acc = val_correct / val_samples

    print(
        f'Epoch {epoch + 1}/{epochs} | '
        f'Train loss {train_loss:.4f}, accuracy {train_acc:.2%} | '
        f'Validation loss {val_loss:.4f}, accuracy {val_acc:.2%}'
    )



model.eval()
test_loss, test_acc = 0, 0
test_correct, test_samples = 0, 0

with torch.inference_mode():
    for batch, (X, y) in enumerate(test_dataloader):
        X, y = X.to(device), y.to(device)
        y_test_pred = model(X)
        loss_test = loss_fn(y_test_pred, y)
        test_loss += loss_test.item()

        test_pred_labels = torch.argmax(y_test_pred, dim=1)
        test_correct += (test_pred_labels == y).sum().item()
        test_samples += len(y)

        test_loss = test_loss / len(test_dataloader)
        test_acc = test_correct / test_samples

print(f'test_accuracy {test_acc:.2%} | test_loss{test_loss:.4f}')


#testing
torch.save(model.state_dict(),'penumio_weights.pth')










