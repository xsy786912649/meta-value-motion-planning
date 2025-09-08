import mat73
import torchvision
import torch
from torch import nn 
from torch.utils.data import Dataset,DataLoader,TensorDataset
from torchvision import datasets, transforms
import time
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from torch.nn import functional as F
import math
from bvp_solver import bvp_solver
from bvp_test import bvp_test
import random
import csv
from multiprocessing import Process,Queue
import multiprocessing

goal_radius=0.5
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.params = [
                    torch.Tensor(512, 6).uniform_(-1./math.sqrt(6), 1./math.sqrt(6)).requires_grad_(),
                    torch.Tensor(512).zero_().requires_grad_(),

                    torch.Tensor(256, 512).uniform_(-1./math.sqrt(512), 1./math.sqrt(512)).requires_grad_(),
                    torch.Tensor(256).zero_().requires_grad_(),

                    torch.Tensor(256, 256).uniform_(-1./math.sqrt(256), 1./math.sqrt(256)).requires_grad_(),
                    torch.Tensor(256).zero_().requires_grad_(),

                    torch.Tensor(128, 256).uniform_(-1./math.sqrt(256), 1./math.sqrt(256)).requires_grad_(),
                    torch.Tensor(128).zero_().requires_grad_(),

                    torch.Tensor(1, 128).uniform_(-1./math.sqrt(128), 1./math.sqrt(128)).requires_grad_(),
                    torch.Tensor(1).zero_().requires_grad_(),
                ]

    def dense(self, x, params):
        x = F.linear(x, params[0], params[1])
        x = F.relu(x)

        x = F.linear(x, params[2], params[3])
        x = F.relu(x)

        x = F.linear(x, params[4], params[5])
        x = F.relu(x)

        x = F.linear(x, params[6], params[7])
        x = F.relu(x)

        x = F.linear(x, params[8], params[9])
        return x

    def input_process(self, x):
        x_position,x_theta=x.split([2,1],dim=1)
        x_sin=torch.sin(x_theta)/4.0
        x_cos=torch.cos(x_theta)/4.0
        x_sin_2=torch.sin(2*x_theta)/4.0
        x_cos_2=torch.cos(2*x_theta)/4.0
        return torch.cat((x_position,x_sin,x_cos,x_sin_2,x_cos_2), 1)

    def forward(self, x, params):
        return self.dense(self.input_process(x), params)

def my_mse_loss(outputs, Q):
    return torch.mean(10*torch.square(outputs - Q)) 

def predict(model, pre_x):
    outputs=[]
    pre=torch.tensor(pre_x).float().to(device)
    with torch.no_grad():
        inputs = pre.to(device)
        output = model.dense(model.input_process(inputs),model.params) #for V
        outputs = output.cpu().numpy()
    outputs=np.array(outputs)
    return outputs

def predict_for_all(model,position_now,bias_goal):
    position_x_list=[]
    position_y_list=[]
    position_theta_list=[]
    v_x_list=[]
    v_y_list=[]
    v_theta_list=[]
    v_list=[]
    i=0
    goal=0
    while i<5000:
        i=i+1
        if (position_now[0]-bias_goal[0]-2.5)*(position_now[0]-bias_goal[0]-2.5)+(position_now[1]-bias_goal[1]-2.5)*(position_now[1]-bias_goal[1]-2.5)<2*goal_radius*goal_radius: 
            goal=1 
            print('goal') 
            #print(i) 
            break 
        else:
            a=np.random.uniform(0.3,0.4)
            b=np.random.uniform(0.1,0.4)
            pre_x=[]
            pre_x.append([position_now[0]-b,position_now[1],position_now[2]])
            pre_x.append([position_now[0],position_now[1]-b,position_now[2]])
            pre_x.append([position_now[0]+b,position_now[1],position_now[2]])
            pre_x.append([position_now[0],position_now[1]+b,position_now[2]])
            pre_x.append([position_now[0],position_now[1],position_now[2]-a])
            pre_x.append([position_now[0],position_now[1],position_now[2]+a])
            pre_x.append([position_now[0],position_now[1],position_now[2]])
            pre_v=np.array(predict(model, pre_x)).tolist()
            v=pre_v[-1][0]
            v_x=(pre_v[2][0]-pre_v[0][0])/(2*b)
            v_y=(pre_v[3][0]-pre_v[1][0])/(2*b)
            v_theta=(pre_v[5][0]-pre_v[4][0])/(2*a)
            u=[(pre_v[2][0]-pre_v[0][0])/(2*b)/(-2)*np.cos(position_now[2])+(pre_v[3][0]-pre_v[1][0])/(2*b)/(-2)*np.sin(position_now[2]),(pre_v[5][0]-pre_v[4][0])/(2*a)/(-2)]
            position_now=[position_now[0]+u[0]*0.01*np.cos(position_now[2]),position_now[1]+u[0]*0.01*np.sin(position_now[2]),position_now[2]+u[1]*0.01]
            #print("control:    "+str(u))
            #print("position:    "+str(position_now))
            #if np.abs(u[0])>0.03:
            position_x_list.append(position_now[0])
            position_y_list.append(position_now[1])
            position_theta_list.append(position_now[2])
            v_x_list.append(v_x)
            v_y_list.append(v_y)
            v_theta_list.append(v_theta)
            v_list.append(v)
    return np.array([position_x_list,position_y_list,position_theta_list,v_x_list,v_y_list,v_theta_list,v_list]),goal

def fun1(train_q,bias_goal,model_bvp,goal_point,lock,tra_num,i):
    print('children process%s' %i)
    i=0 
    while (i<tra_num): 
        if i%16==1 or i%16==2:
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            a=np.random.uniform(-2 , 0)
            b=np.random.uniform(-2 , 0)
        
        elif i%16==3:
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            a=np.random.uniform(-3 , -1)
            b=np.random.uniform(1 , 3)

        elif i%16==5 :#tra_num/8:
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            a=np.random.uniform(1 , 3)
            b=np.random.uniform(-3 , -1)

        elif i%16==6 or i%16==7 or i%16==8: #tra_num/8:
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            a=np.random.uniform(-5,0)
            b=np.random.uniform(-5,0)

        elif i%16==4: #tra_num/8:
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            a=np.random.uniform(0,5)
            b=np.random.uniform(0,5)

        elif i%16==9: #tra_num/8:
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            a=np.random.uniform(3,5)
            b=np.random.uniform(3,5)

        elif i==tra_num-1: #tra_num/8:
            c=np.pi*0.25
            a=5
            b=5

        elif i==tra_num-5: #tra_num/8:
            c=-np.pi*0.25
            a=4
            b=5

        elif i==tra_num-3: #tra_num/8:
            c=0
            a=5
            b=4
            
        else:
            a=np.random.uniform(-5,5)
            b=np.random.uniform(-5,5)
            #r=np.random.uniform(1,8)
            #p=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            c=np.random.uniform(-np.pi*0.99,np.pi*0.99)
            #a=r*np.cos(p)+bias_goal[0]+2.5
            #b=r*np.sin(p)+bias_goal[1]+2.5
            if a>5 or b>5 or a<-5 or b<-5 or (a-bias_goal[0]-2.5)*(a-bias_goal[0]-2.5)+(b-bias_goal[1]-2.5)*(b-bias_goal[1]-2.5)>100:
                continue

        if (a-bias_goal[0]-2.5)*(a-bias_goal[0]-2.5)+(b-bias_goal[1]-2.5)*(b-bias_goal[1]-2.5)<0.9:
            continue
        else:
            init_point=[a,b,c]
            print(init_point)
            
        ini_all,goal=predict_for_all(model_bvp,init_point,bias_goal)
        if goal==0:
            print('no_goal')
            print("---------------------------------")
            continue
        print(len(ini_all[0]))
        train_bvp_x,train_bvp_y,success,success1=bvp_test(init_point,goal_point,ini_all)
        #bvp_solver(init_point,goal_point,ini_all)
        if success and success1:
            print('yes')
            lock.acquire()
            train_q.put([train_bvp_x,train_bvp_y])
            lock.release()
            i=i+1
        print("---------------------------------")
    print("finished")


def fast_adaptation(goal_point=[4,1],tra_num=2):

    bias_goal=[goal_point[0]-2.5,goal_point[1]-2.5]#for bvp
    if goal_point==[1,4]:
        model_test_save='pkl_bvp\\1.0_4.0.pkl'
        csv_reader = csv.reader(open("../data/obs_rect_optimal_value_1.0_4.0_20.csv"))
        meta_model_name='model_unicycle_meta_withrect.pkl'
        model_bvp_name='pkl_withrect\\1.0_4.0.pkl'
    elif goal_point==[4,4]:
        model_test_save='pkl_bvp\\4.0_4.0.pkl'
        csv_reader = csv.reader(open("../data/optimal_value_4.0_4.0_20.csv"))
        meta_model_name='model_unicycle_meta_withrect.pkl'
        model_bvp_name='pkl_withrect\\4.0_4.0.pkl'
    elif goal_point==[4,1]:
        model_test_save='pkl_bvp\\4.0_1.0.pkl'
        csv_reader = csv.reader(open("../data/obs_rect_optimal_value_4.0_1.0_20.csv"))
        meta_model_name='model_unicycle_meta_withrect.pkl'
        model_bvp_name='pkl_withrect\\4.0_1.0.pkl'
    elif goal_point==[1,1]:
        model_test_save='pkl_bvp\\1.0_1.0.pkl'
        csv_reader = csv.reader(open("../data/obs_optimal_value_1.0_1.0_20.csv"))
        meta_model_name='model_unicycle_meta_withrect.pkl'
        model_bvp_name='pkl_withrect\\1.0_1.0.pkl'

    x_train_list=[]
    y_train_list=[]
    for line in csv_reader:
        if line!=[]:
            x_train_list.append([float(line[0]),float(line[1]),float(line[2])])
            y_train_list.append([float(line[3])])
    x_train=np.array(x_train_list)
    y_train=np.array(y_train_list)

    meta_alpha=0.0001
    batch_size_K = int(256 * tra_num / 16)
    
    
    model_bvp= torch.load(model_bvp_name)

    train_bvp_x_list=[]
    train_bvp_y_list=[]
    
    manager = multiprocessing.Manager()
    train_q = manager.Queue()

    lock = multiprocessing.Lock() 

    n=4
    tra_num1=int(tra_num/4)
    p1 = Process(target=fun1,args=(train_q,bias_goal,model_bvp,goal_point,lock,tra_num1,1,))  
    p2 = Process(target=fun1,args=(train_q,bias_goal,model_bvp,goal_point,lock,tra_num1,2,))  
    p3 = Process(target=fun1,args=(train_q,bias_goal,model_bvp,goal_point,lock,tra_num1,3,)) 
    p4 = Process(target=fun1,args=(train_q,bias_goal,model_bvp,goal_point,lock,tra_num1,4,))  
    p1.start()
    p2.start()
    p3.start()
    p4.start()
    time_start=time.time() 
    p1.join()
    p2.join()
    p3.join()
    p4.join()

    time_end=time.time()
    while not train_q.empty():
        xxx=train_q.get()
        train_bvp_x_list=train_bvp_x_list+xxx[0]
        train_bvp_y_list=train_bvp_y_list+xxx[1]

    
    #for i in range(len(train_bvp_x_list)):
    
    a=int(len(train_bvp_x_list)/30)
    for i in range(a):
        r=np.random.uniform(0,goal_radius/2)
        r1=np.random.uniform(goal_radius/2,0.8*goal_radius)
        theta=np.random.uniform(-np.pi,np.pi)
        theta1=np.random.uniform(-np.pi,np.pi)
        train_bvp_x_list.append([r*np.cos(theta)+goal_point[0],r*np.sin(theta)+goal_point[1],theta1])
        train_bvp_y_list.append([0])
        #train_bvp_x_list.append([r1*np.cos(theta1)+goal_point[0],r1*np.sin(theta1)+goal_point[1],theta])
        #train_bvp_y_list.append([-0.0])
        
    print("number of bvp states",len(train_bvp_x_list))
    
    print('time cost:   ',str(time_end-time_start),'s')
    
    data_loader_train = torch.utils.data.DataLoader(TensorDataset(torch.tensor(train_bvp_x_list).float(),torch.tensor(train_bvp_y_list).float()),shuffle = True, batch_size = batch_size_K)
    data_loader_test = torch.utils.data.DataLoader(TensorDataset(torch.tensor(x_train).float(),torch.tensor(y_train).float()),shuffle = True, batch_size = y_train.shape[0])
    
    for step_train, (features, labels) in enumerate(data_loader_train, 1):
        if step_train>=2:
            break
        
        xxxx=np.array(features)
        plt.scatter(xxxx[:,0], xxxx[:,1], alpha=0.6)  # 绘制散点图，透明度为0.6（这样颜色浅一点，比较好看）
        plt.show()
        
        fig = plt.figure()
        ax = Axes3D(fig)
        ax.scatter(xxxx[:,0], xxxx[:,1], labels[:,0], s=1, alpha=0.5)
        plt.show()

        pre_v=np.array(predict(model_bvp, xxxx))
        fig = plt.figure()
        ax = Axes3D(fig)
        ax.scatter(xxxx[:,0], xxxx[:,1], pre_v, s=1, alpha=0.4)
        plt.show()
        
        model = torch.load(meta_model_name)
        model =model.to(device)

        time_start=time.time()
        features = features.to(device)
        labels = labels.to(device)
    
        outputs = model(features,model.params)
        loss_train = my_mse_loss(outputs, labels)
        #grads = torch.autograd.grad(loss_train, model.params, create_graph=True)
        #[(grads[i].retain_grad()) for i in range(len(model.params))]
        #model.params = [(model.params[i] - meta_alpha*grads[i]) for i in range(len(model.params))]
        for i in range(10):
            if i==0:
                grads = torch.autograd.grad(loss_train, model.params)
                #[(grads[i].retain_grad()) for i in range(len(model.params))]
                model.params = [(model.params[i] - meta_alpha*grads[i]) for i in range(len(model.params))]
            else:
                outputs = model(features,model.params)
                loss_train = my_mse_loss(outputs, labels)
                grads = torch.autograd.grad(loss_train, model.params)
                #[(grads[i].retain_grad()) for i in range(len(model.params))]
                model.params = [(model.params[i] - 0.5*meta_alpha*grads[i]) for i in range(len(model.params))]

        time_end=time.time()
        print('time cost:   ',str(time_end-time_start),'s')

        for step_train, (features, labels) in enumerate(data_loader_test, 1):
            features = features.to(device)
            labels = labels.to(device)
            outputs = model(features,model.params)
            loss_train = my_mse_loss(outputs, labels)
            print(loss_train.item())

    torch.save(model, model_test_save)
    #model.eval()
    
    
    '''
    pre_x=[]
    for i in range(200):
        for j in range(200):
            pre_x.append([-5+0.05*i+0.02,-5+0.05*j+0.02, 3.14])

    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(pre_x)
    z=pre_v[:,0]
    x=pre_x[:,0]
    y=pre_x[:,1]
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x, y, z, s=1, alpha=0.4)
    plt.show()

    
    pre_x=[]
    for i in range(2000):
        x_2=2.5
        x_1=-5+0.005*i
        x_3=0
        pre_x.append([x_1,x_2,x_3])
    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(pre_x)
    z=pre_v[:,0]
    x=pre_x[:,0]
    plt.scatter(x, z, 1, alpha=0.4)
    plt.grid()
    plt.show()

    pre_x=[]
    for i in range(2000):
        x_1=2.5
        x_2=2.5
        x_3=np.pi*i/1000-np.pi
        pre_x.append([x_1,x_2,x_3])
    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(range(-1000,1000))/1000*np.pi
    z=pre_v[:,0]
    x=pre_x
    plt.scatter(x, z, 1, alpha=0.4)
    plt.grid()
    plt.show()

    origal_x=[]
    origal_v=[]
    for i in range(y_train.shape[0]):
        if (x_train[:,2][i]==0):
            origal_x.append(x_train[i])
            origal_v.append(y_train[i])
    pre_v=np.array(predict(model, origal_x))
    origal_v=np.array(origal_v)
    origal_x=np.array(origal_x)
    z=origal_v[:,0]
    z_error_over_value=np.abs(origal_v[:,0]-pre_v[:,0])/origal_v[:,0]
    z_error=(origal_v[:,0]-pre_v[:,0])
    z1=np.abs(origal_v[:,0]-pre_v[:,0])*np.abs(origal_v[:,0]-pre_v[:,0])
    z2=origal_v[:,0]*origal_v[:,0]
    x=origal_x[:,0]
    y=origal_x[:,1]
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x, y, z, s=1, alpha=0.4)
    plt.show()
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x, y, z_error, s=1, alpha=0.4)
    plt.show()
    #print(sum(z1)/sum(z2))
    '''

if  __name__ == '__main__':
    tra_num_ori=128
    tra_num=tra_num_ori
    #fast_adaptation([4,1],tra_num)
    #fast_adaptation([1,4],tra_num)
    fast_adaptation([4,4],tra_num)
    #fast_adaptation([1,1],tra_num)
