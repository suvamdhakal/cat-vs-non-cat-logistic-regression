import numpy as np
import matplotlib.pyplot as plt
import h5py
from PIL import Image
from scipy import ndimage
from lr_utils import load_dataset


train_set_x_orig, train_set_y, test_set_x_orig, test_set_y, classes = load_dataset()

print(train_set_x_orig.shape)

train_set_x_flatten = train_set_x_orig.reshape(train_set_x_orig.shape[1]*train_set_x_orig.shape[2]*train_set_x_orig.shape[3],train_set_x_orig.shape[0])
test_set_x_flatten = test_set_x_orig.reshape(test_set_x_orig.shape[1]*test_set_x_orig.shape[2]*test_set_x_orig.shape[3],test_set_x_orig.shape[0])

print(train_set_x_flatten.shape)


train_set_x = train_set_x_flatten/255.
test_set_x = test_set_x_flatten/255.

def sigmoid(z):
    s = 1/(1+np.exp(-z))
    return s

def initialize_with_zeros(dim):
    w = np.zeros((dim,1))
    b = 0

    return w,b


def propagate(w,b,X,Y):
    m = X.shape[1]
    A = sigmoid(np.dot(w.T,X)+b)
    cost = np.sum(((-np.log(A))*Y + (-np.log(1-A))*(1-Y)))/m
    dw = (np.dot(X,(A-Y).T))/m
    db = (np.sum(A-Y))/m

    cost = np.squeeze(cost)

    grads = {
        "dw" :dw,
        "db" :db
    }
    return grads, cost

w, b, X, Y = np.array([[1.],[2.]]), 2., np.array([[1.,2.,-1.],[3.,4.,-3.2]]), np.array([[1,0,1]])

grads, cost = propagate(w,b,X,Y)
print(f"dw = {grads['dw']}\ndb = {grads['db']}")
print(f"cost = {cost}")

def optimize(w,b,X,Y,num_iters,alpha,print_cost = False):
    costs = []
    for i in range(num_iters):
        grads, cost = propagate(w,b,X,Y)

        dw = grads['dw']
        db = grads['db']

        w = w - (alpha*dw)
        b = b - (alpha*db)

        if i%100 == 0:
            costs.append(cost)

        if print_cost and i%100 == 0:
            print(f"cost after iteration {i}: {cost}")

    parameters = {
            "w":w,
            "b":b
        }

    gradients = {
            "dw":dw,
            "db":db
        }

    return parameters, gradients, costs

parameters, gradients, costs = optimize(w,b,X,Y,num_iters=1000, alpha = 0.009, print_cost = True)
print(f"w: {parameters['w']}")
print(f"b: {parameters['b']}")
print(f"dw: {gradients['dw']}")
print(f"db: {gradients['db']}")
print(f"costs:\n{costs}")

plt.plot(costs)
plt.show()

def predict(w,b,X):
    m = X.shape[1]
    Y_prediction = np.zeros((1,m))
    w = w.reshape(X.shape[0],1)

    A = sigmoid(np.dot(w.T, X) + b)

    Y_prediction = (A >= 0.5) * 1.0

    return Y_prediction    

def model(X_train, Y_train, X_test, Y_test, num_iters = 2000, alpha = 0.5, print_cost = False):
    w, b = initialize_with_zeros(X_train.shape[0])

    parameters, grads, costs = optimize(w,b,X_train,Y_train, num_iters, alpha, print_cost)

    w = parameters['w']
    b = parameters['b']

    Y_prediction_test = predict(w,b,X_test)
    Y_prediction_train = predict(w,b,X_train)

    print(f"train accuracy:{(100-np.mean(np.abs(Y_prediction_train - Y_train))*100)}")
    print(f"test accuracy:{(100-np.mean(np.abs(Y_prediction_test - Y_test))*100)}")
    
    d = {
        "costs" : costs,
        "Y_prediction_test" : Y_prediction_test,
        "Y_prediction_train" : Y_prediction_train,
        "w" : w,
        "b" : b,
        "alpha" : alpha,
        "num_iters": num_iters
    }

    return d

d = model(train_set_x, train_set_y, test_set_x, test_set_y, num_iters=2000, alpha = 0.005, print_cost = True)

cost = np.squeeze(d['costs'])
plt.plot(cost)
plt.ylabel('cost')
plt.xlabel('iterations(per 100)')
plt.title(f"learning rate{d['alpha']}")
plt.show()

def my_predict(image_path, w, b):
    image = Image.open(image_path).convert("RGB")

    plt.imshow(image)
    plt.axis('off')
    plt.show()

    image = image.resize((64, 64))
    image = np.array(image)
    image = image.reshape(64*64*3, 1)
    image = image / 255.

    prediction = predict(w, b, image)

    if prediction[0, 0] == 1:
        print("Prediction: CAT")
    else:
        print("Prediction: NOT A CAT")

    return prediction

w = d['w']
b = d['b']

my_predict("gohan.jpg", w, b)
