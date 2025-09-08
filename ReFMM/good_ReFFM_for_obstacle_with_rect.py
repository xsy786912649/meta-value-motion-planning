import matplotlib.pyplot as plt
import numpy as np
import math
import time
from queue import PriorityQueue
import copy
#import cvxpy
#import cvxopt

#goal_point_x=4
#goal_point_y=4
goal_r=0.4
obstacle_x=-1.0
obstacle_y=-1.0
obstacle_r=1.0

obstacle_x1=-2.0
obstacle_y1=2.0
obstacle_r1=1.0

obstacle_x2=2.0
obstacle_y2=-2.0
obstacle_r2=1.0

import csv
import random

#number_x=40 #resolution 0.25
#number_y=40 #resolution 0.25
#number_z=40 #resolution 0.0628*2.5

number_x=20
number_y=20
number_z=20

def main(goal_point_x,goal_point_y):
    state_list1=[]
    state_list2=[]
    state_list=[]
    for i in range(number_x+1):
        for j in range(number_y+1):
            for p in range(number_z):  #[-pi,pi)
                state_list1.append((i*10.0/number_x-5.0,     j*10.0/number_y-5.0,    round(2*p-number_z)/number_z*np.pi))

    for i in range(number_x):
        for j in range(number_y):
            for p in range(number_z): 
                state_list2.append((i*10.0/number_x-5.0+ 5.0/number_x,    j*10.0/number_y-5.0+ 5.0/number_y,    round(2*p-number_z+ 1)/number_z*np.pi))

    state_list=state_list1+state_list2
    
    def get_connection_simplices(state=(0,0,0)):
        connection_simplices_list=[]
        if state in state_list1:
            theta_plus=round((state[2]*number_z+np.pi)/np.pi)/number_z*np.pi
            if theta_plus>= np.pi:
                theta_plus=round((theta_plus*number_z-2*np.pi*number_z)/np.pi)/number_z*np.pi

            theta_plus_plus=round((state[2]*number_z+2*np.pi)/np.pi)/number_z*np.pi
            if theta_plus_plus>= np.pi:
                theta_plus_plus=round((theta_plus_plus*number_z-2*np.pi*number_z)/np.pi)/number_z*np.pi

            theta_min_min=round((state[2]*number_z-2*np.pi)/np.pi)/number_z*np.pi
            if theta_min_min< -np.pi:
                theta_min_min=round((theta_min_min*number_z+2*np.pi*number_z)/np.pi)/number_z*np.pi

            theta_min=round((state[2]*number_z-np.pi)/np.pi)/number_z*np.pi
            if theta_min< -np.pi:
                theta_min=round((theta_min*number_z+2*np.pi*number_z)/np.pi)/number_z*np.pi

            #---
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0], state[1]+10.0/number_y, theta_plus_plus), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1]+10.0/number_y, state[2]), (state[0], state[1]+10.0/number_y, theta_plus_plus), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0]+10.0/number_x, state[1], theta_plus_plus), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]+10.0/number_x, state[1], state[2]), (state[0]+10.0/number_x, state[1], theta_plus_plus), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1]+10.0/number_y, state[2]), (state[0]+10.0/number_x, state[1], state[2]), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])

            #+++
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1], state[2]), (state[0], state[1]-10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1], state[2]), (state[0]-10.0/number_x, state[1], theta_min_min), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0]-10.0/number_x, state[1], theta_min_min), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0], state[1]-10.0/number_y, theta_min_min), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1]-10.0/number_y, theta_min_min), (state[0], state[1]-10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min)])

            #--+
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0]+10.0/number_x, state[1], state[2]), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0], state[1]+10.0/number_y, state[2]), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]+10.0/number_x, state[1], state[2]), (state[0], state[1]+10.0/number_y, state[2]), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_min)])

            #++-
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0]-10.0/number_x, state[1], state[2]), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0], state[1]-10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1], state[2]), (state[0], state[1]-10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_plus)])

            #+--
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0]-10.0/number_x, state[1], state[2]), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0], state[1]+10.0/number_y, theta_plus_plus), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1]+10.0/number_y, state[2]), (state[0], state[1]+10.0/number_y, theta_plus_plus), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1], state[2]), (state[0]-10.0/number_x, state[1]+10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1]+10.0/number_y, state[2]), (state[0]-10.0/number_x, state[1]+10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])

            #-++
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0]+10.0/number_x, state[1], state[2]), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0], state[1]-10.0/number_y, theta_min_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1]-10.0/number_y, state[2]), (state[0], state[1]-10.0/number_y, theta_min_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]+10.0/number_x, state[1], state[2]), (state[0]+10.0/number_x, state[1]-10.0/number_y, state[2]), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1]-10.0/number_y, state[2]), (state[0]+10.0/number_x, state[1]-10.0/number_y, state[2]), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min)])
            
            #+-+
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1]+10.0/number_y, state[2]), (state[0]-10.0/number_x, state[1], state[2]), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1]+10.0/number_y, state[2]), (state[0], state[1]+10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]-10.0/number_x, state[1], state[2]), (state[0]-10.0/number_x, state[1], theta_min_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0]-10.0/number_x, state[1], theta_min_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0], state[1], theta_min_min), (state[0], state[1]+10.0/number_y, state[2]), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])

            #-+-
            connection_simplices_list.append([(state[0]+10.0/number_x, state[1]-10.0/number_y, state[2]), (state[0]+10.0/number_x, state[1], state[2]), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]+10.0/number_x, state[1]-10.0/number_y, state[2]), (state[0], state[1]-10.0/number_y, state[2]), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]+10.0/number_x, state[1], state[2]), (state[0]+10.0/number_x, state[1], theta_plus_plus), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0]+10.0/number_x, state[1], theta_plus_plus), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0], state[1], theta_plus_plus), (state[0], state[1]-10.0/number_y, state[2]), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])

            connection_simplices_dup=copy.deepcopy(connection_simplices_list)
            for ele in connection_simplices_dup:
                for el in ele:
                    if el[0]>5 or el[1]>5 or el[1]<-5 or el[0]<-5:
                        connection_simplices_list.remove(ele)
                        break


        elif state in state_list2:
            theta_plus=round((state[2]*number_z+np.pi)/np.pi)/number_z*np.pi
            if theta_plus>= np.pi:
                theta_plus= round((theta_plus*number_z-2*np.pi*number_z)/np.pi)/number_z*np.pi
            theta_min=round((state[2]*number_z-np.pi)/np.pi)/number_z*np.pi
            if theta_min< -np.pi:
                theta_min= round((theta_min*number_z+2*np.pi*number_z)/np.pi)/number_z*np.pi
            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]+5.0/number_x, state[1]+5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min)])
            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]-5.0/number_y, theta_plus), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])

            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]-5.0/number_y, theta_plus), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]+5.0/number_x, state[1]+5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])

            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]-5.0/number_y, theta_plus), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]-5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min), (state[0]-5.0/number_x, state[1]+5.0/number_y, theta_plus), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])
            connection_simplices_list.append([(state[0]-5.0/number_x, state[1]+5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_min), (state[0]+5.0/number_x, state[1]+5.0/number_y, theta_plus)])

        '''
        new_connection_simplices_list=[]
        for ele in connection_simplices_list:
            new_connection_simplices_temp=[]
            for el in ele:
                for state in state_list:
                    if (np.abs(state[0]-el[0])<0.000001 and np.abs(state[1]-el[1])<0.000001 and np.abs(state[2]-el[2])<0.000001):
                        new_connection_simplices_temp.append((state[0],state[1],state[2]))
                        break
            if len(new_connection_simplices_temp)==3:
                new_connection_simplices_list.append(new_connection_simplices_temp)
            else:
                print("ooooooooooooooooooooo")
                print(ele)
                input()
        '''
        return connection_simplices_list


    def da(point0, point1, point2, point3):
        a = (point2[1]-point1[1])*(point3[2]-point1[2])-(point2[2]-point1[2])*(point3[1]-point1[1]) 
        b = (point2[2]-point1[2])*(point3[0]-point1[0])-(point2[0]-point1[0])*(point3[2]-point1[2]) 
        c = (point2[0]-point1[0])*(point3[1]-point1[1])-(point2[1]-point1[1])*(point3[0]-point1[0])
        d = -(a*point1[0]+b*point1[1]+c*point1[2])
        H=np.abs(a*point0[0]+b*point0[1]+c*point0[2]+d)/np.sqrt(a*a+b*b+c*c)
        '''
        X=np.array([point1,point2,point3])
        y=np.array([[-1],[-1],[-1]])
        A=np.linalg.inv(X)@y
        a=float(A[0])
        b=float(A[1])
        c=float(A[2])
        d=1
        H=np.abs(a*point0[0]+b*point0[1]+c*point0[2]+d)/np.sqrt(a*a+b*b+c*c)
        '''
        vector=np.array([(point2[1]-point1[1])*(point3[2]-point1[2])-(point2[2]-point1[2])*(point3[1]-point1[1]),
         (point2[2]-point1[2])*(point3[0]-point1[0])-(point2[0]-point1[0])*(point3[2]-point1[2]),
         (point2[0]-point1[0])*(point3[1]-point1[1])-(point2[1]-point1[1])*(point3[0]-point1[0])])
        vector_norm=vector/np.linalg.norm(vector)
        if vector_norm@(np.array(point1)-np.array(point0))>=0:
            return -vector_norm/H
        else:
            return vector_norm/H

    def compute_da(point0, point1, point2, point3):
        return da(point1,point0,point2,point3),da(point2,point0,point1,point3),da(point3,point0,point1,point2)

    value_dict={}
    control_dict={}
    key_dict={}
    done_list=[]
    for ele in state_list:
        value_dict[ele]=50
        key_dict[ele]=50
        control_dict[ele]=(0,0)

    total_state=len(state_list)
    print(total_state)

    def get_value(root_state, update_state, simplex):
        if np.power(update_state[0]-goal_point_x,2)+np.power(update_state[1]-goal_point_y,2)<=goal_r*goal_r:
            return [0,0,0]
        else:
            simplex1=copy.deepcopy(simplex)
            simplex1.remove(update_state)
            p1=np.array(simplex1[0])
            p2=np.array(simplex1[1])
            p3=np.array(root_state)
            if p1[2]-update_state[2]>np.pi:
                p1=simplex1[0]-np.array([0,0,2*np.pi])
            if p1[2]-update_state[2]<-np.pi:
                p1=simplex1[0]+np.array([0,0,2*np.pi])
            if p2[2]-update_state[2]>np.pi:
                p2=simplex1[1]-np.array([0,0,2*np.pi])
            if p2[2]-update_state[2]<-np.pi:
                p2=simplex1[1]+np.array([0,0,2*np.pi])
            if p3[2]-update_state[2]>np.pi:
                p3=root_state-np.array([0,0,2*np.pi])
            if p3[2]-update_state[2]<-np.pi:
                p3=root_state+np.array([0,0,2*np.pi])
            norm =np.array([np.sin(update_state[2]),-np.cos(update_state[2]),0])
            if ((p1-update_state)@ norm/(np.linalg.norm(p1-update_state))>0.0 and (p2-update_state)@ norm/(np.linalg.norm(p2-update_state))>0.0 and (p3-update_state)@ norm/(np.linalg.norm(p3-update_state))>0.0) or \
                ((p1-update_state)@ norm/(np.linalg.norm(p1-update_state))<-0.0 and (p2-update_state)@ norm/(np.linalg.norm(p2-update_state))<-0.0 and (p3-update_state)@ norm/(np.linalg.norm(p3-update_state))<-0.0) :
                return [0,0,value_dict[update_state]]
            else:
                value=50
                ou=0
                ov=0
                i=0
                n=0
                while n<500:
                    n=n+1
                    a=random.uniform(0, 1)
                    b=random.uniform(0, 1)
                    c=random.uniform(0, 1)
                    if n==1:
                        a=1
                        b=0
                        c=0
                    if n==2:
                        a=0
                        b=1
                        c=0
                    if n==3:
                        a=0
                        b=0
                        c=1
                    d=a+b+c
                    a1=a/d
                    b1=b/d
                    c1=c/d
                    vector=a1*p1+b1*p2+c1*p3-update_state
                    '''
                    print(vector)
                    print(vector@norm/(np.linalg.norm(vector) * np.linalg.norm(norm)) )
                    print(a1)
                    print(b1)
                    print(c1)
                    input()
                    '''
                    if np.abs(vector@norm/(np.linalg.norm(vector) * np.linalg.norm(norm)) )< 0.2:
                        i=i+1
                        if i>20:
                            break
                        C=np.exp(-4*((np.power(update_state[0]+vector[0]/2-obstacle_x,2)+np.power(update_state[1]+vector[1]/2-obstacle_y,2)-obstacle_r*obstacle_r* 1.44 )))+np.exp(-6*((np.power(np.abs(update_state[0]+vector[0]/2-obstacle_x1)+np.abs(update_state[1]+vector[1]/2-obstacle_y1),2)-obstacle_r1*obstacle_r1* 1.44 )))+np.exp(-6*((np.power(np.abs(update_state[0]+vector[0]/2-obstacle_x2)+np.abs(update_state[1]+vector[1]/2-obstacle_y2),2)-obstacle_r2*obstacle_r2* 1.44 )))
                        '''
                        if np.power(update_state[0]+vector[0]/2-obstacle_x,2)+np.power(update_state[1]+vector[1]/2-obstacle_y,2)-obstacle_r*obstacle_r <0:
                            C= np.exp(5 * 0.44)
                        C=np.minimum(np.exp(-5*((np.power(update_state[0]+vector[0]/2-obstacle_x,2)+np.power(update_state[1]+vector[1]/2-obstacle_y,2)-obstacle_r*obstacle_r* 1.44 ))),np.exp(5 * 0.44))
                        '''
                        t=np.linalg.norm(vector)*math.sqrt(1+C)
                        u=math.sqrt(vector[0]*vector[0]+vector[1]*vector[1])/t
                        v=vector[2]/t
                        if np.array([u*np.cos(update_state[2]),u*np.sin(update_state[2]),0])@vector<0:
                            u=-u
                        value1=a1*value_dict[simplex1[0]]+b1*value_dict[simplex1[1]]+c1*value_dict[root_state]+(u*u+v*v+np.maximum(0,-1+2/(1+np.exp(-8*(np.power(update_state[0]-goal_point_x,2)+np.power(update_state[1]-goal_point_y,2)-goal_r*goal_r )))))*t
                        if value1<value:
                            value=value1
                            ou=u
                            ov=v
                #print("i: "+str(i))
                if i==0:
                    print(p1-update_state)
                    print(p2-update_state)
                    print(p3-update_state)
                    print(update_state)
                    print(norm)
                    print((p1-update_state)@norm)
                    print((p2-update_state)@norm)
                    print((p3-update_state)@norm)
                    input()
                    return [0,0,value_dict[update_state]]
                else:
                    return [ou,ov,value]
            

            '''
            simplex1=copy.deepcopy(simplex)
            simplex1.remove(update_state)

            da1,da2,da3=compute_da(update_state, simplex1[0], simplex1[1], root_state)
            da0=-da1-da2-da3
            V=value_dict[simplex1[0]]*da1+value_dict[simplex1[1]]*da2+value_dict[root_state]*da3
            
            V0=value_dict[update_state]#variable
            ou=0
            ov=0
            
            x = cvxpy.Variable(2)
            cost=(V[0]*np.cos(update_state[2]) + V[1]*np.sin(update_state[2]))* x[0] + V[2] * x[1] 
            cost=cost + V0*(da0[0]*np.cos(update_state[2]) * x[0] + da0[1] * np.sin(update_state[2]) * x[0]+ da0[2]*x[1]) 
            cost=cost+ cvxpy.square(x[0])+cvxpy.square(x[1])+np.maximum(0,-1+2/(1+np.exp(-8*(np.power(update_state[0]-goal_point_x,2)+np.power(update_state[1]-goal_point_y,2)-goal_r*goal_r ))))

            constr=[0<=da1[0]*np.cos(update_state[2])*x[0] + da1[1]*np.sin(update_state[2])*x[0]+da1[2]*x[1],
            0<=da2[0]*np.cos(update_state[2])*x[0] + da2[1]*np.sin(update_state[2])*x[0]+da2[2]*x[1],
            0<=da3[0]*np.cos(update_state[2])*x[0] + da3[1]*np.sin(update_state[2])*x[0]+da3[2]*x[1]
            ]

            prob = cvxpy.Problem(cvxpy.Minimize(cost), constr)
            prob.solve(verbose=False)
        
            if prob.status == cvxpy.OPTIMAL:
                ou = x.value[0]
                ov = x.value[1]
                error=0
                print(cost.value)
            else:
                print(prob.status)
                print('nononononnono')

            a12=da1@np.array([np.cos(update_state[2])*ou,np.sin(update_state[2])*ou, ov])
            a13=da2@np.array([np.cos(update_state[2])*ou,np.sin(update_state[2])*ou, ov])
            a14=da3@np.array([np.cos(update_state[2])*ou,np.sin(update_state[2])*ou, ov])
            if a12>0 or a13>0 or a14>0:
                return [ou,ov,(a12*value_dict[simplex1[0]]+a13*value_dict[simplex1[1]]+a14*value_dict[root_state]+ou*ou+ov*ov+np.maximum(0,-1+2/(1+np.exp(-8*(np.power(update_state[0]-goal_point_x,2)+np.power(update_state[1]-goal_point_y,2)-goal_r*goal_r )))))/(a12+a12+a14)]
            else:
                return [0,0,value_dict[update_state]]
            '''

    start = time.time()
    value_queue = PriorityQueue()

    for ele in state_list:
        if (ele[0]-goal_point_x)*(ele[0]-goal_point_x)+(ele[1]-goal_point_y)*(ele[1]-goal_point_y)<goal_r*goal_r:
            key_dict[ele]=0
            value_queue.put((0,ele))

    while not value_queue.empty():
        print("state number in queue: ")
        print(len(value_queue.queue))
        print("state number done: ")
        print(len(done_list))
        print("processing: ")
        print(len(done_list)/total_state*100.0)

        # print(value_queue.queue)
        next_item = value_queue.get()
        done_list.append(next_item[1])
        value_dict[next_item[1]]=next_item[0]

        
        connection_simplices=get_connection_simplices(next_item[1])
        elapsed_time = time.time() - start

        for simplex in connection_simplices:
            for point in simplex:
                if not (point in done_list):
                    control_value= get_value(next_item[1], point, simplex)
                    control_u=control_value[0]
                    control_v=control_value[1]
                    value=control_value[2]
                    if not (key_dict[point],point) in value_queue.queue:
                        key_dict[point]=value
                        control_dict[point]=(control_u,control_v)
                        value_queue.put((value,point))
                    elif (key_dict[point],point) in value_queue.queue:
                        if value < key_dict[point]:
                            value_queue.queue.remove((key_dict[point],point))
                            key_dict[point]=value
                            control_dict[point]=(control_u,control_v)
                            value_queue.put((value,point))

    elapsed_time = time.time() - start
    print("calc time:{0} [sec]".format(elapsed_time))
    value_list=list(value_dict)

    with open("obs_rect_optimal_value_"+str(goal_point_x)+"_"+str(goal_point_y)+"_"+str(number_x)+".csv","w") as csvfile: 
        writer = csv.writer(csvfile)
        for state in value_list:
            writer.writerow([state[0],state[1],state[2],value_dict[state],control_dict[state][0],control_dict[state][1]])


if __name__ == '__main__':
    '''
    goal_point_x=2.5
    goal_point_y=2.5
    main(goal_point_x,goal_point_y)
    '''
    '''
    for position in [[1.5,0.5],[1.5,1.5],[1.5,3.5],[4.0,0.5],[4.0,1.5],[4.0,3.5]]:
        goal_point_x=position[0]
        goal_point_y=position[1]
        main(goal_point_x,goal_point_y)
    '''
    '''
    list0=[1.0,4.0]
    list1=[1.0,4.0]
    for x in list0:
        for y in list1:
            goal_point_x=x
            goal_point_y=y
            main(goal_point_x,goal_point_y)
    '''
    '''
    list0=[0.5,1.3,2.1]
    list1=[0.4,1.2,2.0,2.8,3.6,4.4] 
    for y in list1:
        for x in list0:
            goal_point_x=x
            goal_point_y=y
            main(goal_point_x,goal_point_y)
    '''
    '''
    list0=[0.5,1.3,2.1]
    list1=[0.8,1.6,2.4,3.2,4.0,4.8] 
    for y in list1:
        for x in list0:
            goal_point_x=x
            goal_point_y=y
            main(goal_point_x,goal_point_y)
    '''
    

    '''
    list0=[3.6, 4.4]
    list1=[0.4,1.2,2.0,2.8,3.6,4.4] 
    for y in list1:
        for x in list0:
            goal_point_x=x
            goal_point_y=y
            main(goal_point_x,goal_point_y)
    '''

    '''
    list0=[3.6, 4.4]
    list1=[0.8,1.6,2.4,3.2,4.0,4.8] 
    for y in list1:
        for x in list0:
            goal_point_x=x
            goal_point_y=y
            main(goal_point_x,goal_point_y)
    '''


    