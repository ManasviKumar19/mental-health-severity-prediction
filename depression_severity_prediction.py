#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from pygam import GAM, s, f, LinearGAM
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeRegressor, plot_tree


# ## Loading the MH Predict Data

# In[2]:


MH_data = pd.read_csv("C:/Users/manas/Downloads/MHpredict.csv")


# #### We split the data using random seed that is my student number

# In[3]:


random_seed = 3938425


# In[4]:


np.random.seed(seed = random_seed)


# ### Splitting the Data into Training and Testing

# In[5]:


train_data, test_data = train_test_split(MH_data, test_size=500, random_state=random_seed)


# In[6]:


train_data


# In[7]:


test_data


# In[8]:


for i in train_data:
    print(i)


# ### We map the column values to integer values for fitting in the model

# ### Mapping columns to integer values

# #### Mapping the Train Data

# In[9]:


for col in train_data.columns:
    if type(train_data[col].iloc[0]) == str:
        mapdict = {}
        integer_range = range(len(train_data[col].unique()))
        for i,j in zip(integer_range,train_data[col].unique()):
            mapdict[j] = i
        train_data[col] = train_data[col].map(mapdict)
        
    else:
        continue


# #### Mapping the Test Data

# In[10]:


for col in test_data.columns:
    if type(test_data[col].iloc[0]) == str:
        mapdict = {}
        integer_range = range(len(test_data[col].unique()))
        for i,j in zip(integer_range,test_data[col].unique()):
            mapdict[j] = i
        test_data[col] = test_data[col].map(mapdict)
        
    else:
        continue


# In[11]:


train_data


# In[12]:


test_data


# # Q1

# ## Model Training with Default Parameters

# ### We start the training our 3 models with default parameters 

# ## GAMs
# 

# In[13]:


X_train = train_data.drop('dep_sev_fu', axis=1)
Y_train = train_data['dep_sev_fu']


# In[14]:


X_test = test_data.drop('dep_sev_fu', axis=1)
Y_test = test_data['dep_sev_fu']


# #### Defining the GAM model

# In[15]:


gam = gam = LinearGAM()


# #### Fitting the Data for Training

# In[16]:


gam.fit(X_train,Y_train)


# In[17]:


print(gam.summary())


# In[18]:


predictions = gam.predict(X_test)


# In[19]:


print("Predicted values:", predictions[:5])


# In[20]:


mse = mean_squared_error(Y_test, predictions)


# In[21]:


print("Mean Squared Error (MSE):", mse)


# #### 

# 

# ### Decision Trees

# #### Defining the Decision Tree model

# In[22]:


DecTree = DecisionTreeRegressor(random_state=random_seed)


# #### Fitting the Data for Training

# In[23]:


DecTree.fit(X_train, Y_train)


# In[24]:


DecTree_predictions = DecTree.predict(X_test)


# In[25]:


DecTree_MSE = mean_squared_error(Y_test, DecTree_predictions)


# In[26]:


DecTree_MSE


# In[ ]:





# In[ ]:





# ### SVM

# #### Defining the SVM Model

# In[27]:


SVR_Model = make_pipeline(StandardScaler(), SVR())


# In[28]:


SVR_Model.fit(X_train, Y_train)


# In[29]:


SVR_Pred = SVR_Model.predict(X_test)


# In[30]:


SVR_MSE = mean_squared_error(Y_test,SVR_Pred)


# In[31]:


SVR_MSE


# In[32]:


type(SVR_Pred)


# In[33]:


Y_test_numpy = Y_test.to_numpy()


# In[34]:


type(Y_test_numpy)


# In[35]:


type(SVR_Pred)


# In[36]:


r2_score(Y_test,SVR_Pred)


# # Q2

# ## Parameter Optimization

# ### We use grid search to find optimal parameters for our models and then fit the model on the training set

# ### GAM

# In[37]:


gam_model = GAM(s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7) + s(8) + s(9) + s(10) + s(11))


# In[38]:


params = { 'lam': [0.6, 0.8, 1.0],  }


# In[39]:


GAM_cv_grid_search = GridSearchCV(estimator=gam_model, param_grid=params, cv=5, scoring='neg_mean_squared_error')


# In[40]:


GAM_cv_grid_search.fit(X_train, Y_train)


# In[41]:


GAM_best_params = GAM_cv_grid_search.best_params_
GAM_best_score = GAM_cv_grid_search.best_score_


# In[42]:


GAM_best_params


# In[43]:


GAM_best_score


# In[44]:


GAM_pred = GAM_cv_grid_search.predict(X_test)


# In[45]:


GAM_MSE = mean_squared_error(Y_test,GAM_pred)


# In[46]:


GAM_MSE


# In[47]:


r2_score(Y_test,GAM_pred)


# In[ ]:





# ### Decision Trees

# In[48]:


DecTree = DecisionTreeRegressor(random_state=random_seed)


# In[49]:


DecTree_params = {'max_depth': [None, 5, 10, 15], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4] }              


# In[50]:


DecTree_cv_grid_search = GridSearchCV(estimator=DecTree, param_grid=DecTree_params, cv=5, scoring='neg_mean_squared_error')


# In[51]:


DecTree_cv_grid_search.fit(X_train, Y_train)


# In[52]:


DecTree_predictions = DecTree_cv_grid_search.predict(X_test)


# In[53]:


DecTree_MSE = mean_squared_error(Y_test, DecTree_predictions)


# In[54]:


DecTree_MSE


# In[55]:


DecTree_best_params = DecTree_cv_grid_search.best_params_
DecTree_best_score = DecTree_cv_grid_search.best_score_


# In[56]:


DecTree_best_params


# In[57]:


DecTree_best_score


# In[58]:


r2_score(Y_test,DecTree_predictions)


# ### SVM

# In[59]:


svr_model = SVR()


# In[60]:


SVR_Model = Pipeline([('standardscaler', StandardScaler()), ('svr', svr_model)])


# In[61]:


SVR_params = {'svr__kernel': ['linear', 'poly', 'rbf'], 'svr__C': [0.1, 1, 10] }


# In[62]:


SVM_cv_grid_search = GridSearchCV(estimator=SVR_Model, param_grid=SVR_params, cv=5, scoring='neg_mean_squared_error')


# In[63]:


SVM_cv_grid_search.fit(X_train, Y_train)


# In[64]:


SVM_best_params = SVM_cv_grid_search.best_params_
SVM_best_score = SVM_cv_grid_search.best_score_


# In[65]:


SVM_best_params


# In[66]:


SVM_best_score


# In[67]:


SVM_predictions = SVM_cv_grid_search.predict(X_test)


# In[68]:


SVM_MSE = mean_squared_error(Y_test,SVM_predictions)


# In[69]:


SVM_MSE


# In[70]:


r2_score(Y_test,SVM_predictions)


# In[ ]:





# # Q3

# ## PLOTTING

# #### We now define the final model structure by passing the optimal parameters obtained from the grid search CV

# ### GAM

# In[71]:


GAM_Model_final = GAM(s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7) + s(8) + s(9) + s(10) + s(11), lam=0.6)
GAM_Model_final.fit(X_train, Y_train)


# In[72]:


plt.figure(figsize=(20, 15))
for i, term in enumerate(GAM_Model_final.terms):
    if term.isintercept:
        continue
    Feature_val = GAM_Model_final.generate_X_grid(term=i)
    dep, confidence_dependence = GAM_Model_final.partial_dependence(term=i, width=0.95, X=Feature_val)
    plt.subplot(4, 3, i + 1)
    plt.plot(Feature_val[:, term.feature], dep)
    plt.plot(Feature_val[:, term.feature], confidence_dependence, c='r', ls='--')
    plt.title(f'Feature {i}')
plt.tight_layout()
plt.show()


# In[ ]:





# ### Decision Trees

# In[73]:


DecTree_Final_Model = DecisionTreeRegressor(random_state=random_seed,max_depth=5,min_samples_leaf= 4, min_samples_split= 10)


# In[74]:


DecTree_Final_Model.fit(X_train,Y_train)


# In[75]:


Dec_Tree_feat = DecTree_Final_Model.feature_importances_
labels = np.argsort(Dec_Tree_feat)[::-1]


# In[76]:


plt.figure(figsize=(10, 6))
plt.title("Decision Tree feature importance graph")
plt.bar(range(X_train.shape[1]), Dec_Tree_feat[labels], align="center")
plt.xticks(range(X_train.shape[1]), X_train.columns[labels], rotation=60)
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.show()



# In[ ]:





# ### SVM

# In[77]:


svr_model = SVR(C=0.1,kernel='linear')


# In[78]:


SVR_Model_Final = Pipeline([('standardscaler', StandardScaler()), ('svr', svr_model)])


# In[79]:


SVR_Model_Final.fit(X_train,Y_train)


# In[80]:


coeff_SVR = SVR_Model_Final.named_steps['svr'].coef_[0]


# In[81]:


plt.figure(figsize=(10, 6))
plt.bar(range(len(coeff_SVR)), coeff_SVR)
plt.xticks(range(len(coeff_SVR)), X_train.columns, rotation=60)
plt.xlabel("Column Features")
plt.ylabel("Magnitude")
plt.title("Feature Values in SVR")
plt.show()


# In[ ]:





# In[ ]:





# # Q4

# ### We now set up the Final models with optimal parameters obtained from cross validation and see their performance on the Test set

# #### GAM

# In[82]:


GAM_final_models_pred =GAM_Model_final.predict(X_test)


# In[83]:


GAM_Final_MSE = mean_squared_error(Y_test,GAM_final_models_pred)
print('MSE for GAM model on test set is ', GAM_Final_MSE)


# In[84]:


print('R2 score on test set for GAM model is ',r2_score(Y_test,GAM_final_models_pred))


# In[ ]:





# #### Decision Trees

# In[85]:


Dec_Tree_final_models_pred = DecTree_Final_Model.predict(X_test)


# In[86]:


DECTREE_Final_MSE = mean_squared_error(Y_test,Dec_Tree_final_models_pred)

print('MSE for Decision Tree model on test set is ', DECTREE_Final_MSE)


# In[87]:


print('R2 score on test set for Decision Tree model is ',r2_score(Y_test,Dec_Tree_final_models_pred))


# In[ ]:





# #### SVR

# In[88]:


SVR_final_models_pred = SVR_Model_Final.predict(X_test)


# In[89]:


SVR_Final_MSE = mean_squared_error(Y_test,SVR_final_models_pred)

print('MSE for SVR model on test set is ', SVR_Final_MSE)


# In[90]:


print('R2 score on test set for SVR model is ',r2_score(Y_test,SVR_final_models_pred))


# In[ ]:





# # Q6

#  ### We now load the patient data and evaluate our models on it

# # Loading the Patient Data

# In[91]:


Patient_data = pd.read_csv("C:/Users/manas/Downloads/Patient.csv")


# In[92]:


Patient_data


# In[93]:


for col in MH_data.select_dtypes(include=['category', 'object','bool']).columns:
    Patient_data[col] = pd.Categorical(Patient_data[col], categories=MH_data[col].unique())


# #### Mapping the Patient data to integer values
# 

# In[94]:


for col in Patient_data.columns:
    if type(Patient_data[col].iloc[0]) == str:
        mapdict = {}
        integer_range = range(len(Patient_data[col].unique()))
        for i,j in zip(integer_range,Patient_data[col].unique()):
            mapdict[j] = i
        Patient_data[col] = Patient_data[col].map(mapdict)
        
    else:
        continue


# In[95]:


GAM_Pred_patient = GAM_Model_final.predict(Patient_data)
DECTree_Pred_patient = DecTree_Final_Model.predict(Patient_data)
SVR_Pred_patient = SVR_Model_Final.predict(Patient_data)


# In[96]:


print(f'Decision Tree Prediction: {DECTree_Pred_patient[0]}')
print(f'GAM Prediction: {GAM_Pred_patient[0]}')
print(f'SVR Prediction: {SVR_Pred_patient[0]}')

