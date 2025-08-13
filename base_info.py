import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve
from scipy.stats import chi2_contingency

class base_info():
    def __init__(self,data,features,target,n_bins,bin_pct=0.05):
        self.data = data[data['sample']=='train']
        self.data_oot = data
        self.features = features
        self.target = target
        self.n_bins = n_bins
        self.bin_pct = bin_pct

    def calculate_missing_values(self,data,features):
        """
        计算每个特征的缺失值数量和比例
        """
        missing_count = data[data<0][features].sum()
        missing_percent = (data[data<0][features].sum() / len(data)) * 100
        return pd.DataFrame({
            'missing_count': missing_count,
            'missing_percent': missing_percent
        }) 
    
    def calculate_psi(self,actual,predict,n_bins):
        actual_min = actual.min()
        actual_max= actual.max()
        binlen = (actual_max - actual_min) / n_bins
        cuts = [actual_min + i * binlen for i in range(1,bins)]
        cuts.append(0,-float('inf'))
        cuts.append(float('inf'))
        actual_cuts = np.histogram(actual,bins=cuts) # 统计每个分组中的数量
        predict_cuts = np.histogram(predict, bins=cuts)
        actual_df = pd.DataFrame(actual_cuts[0], columns=['actual'])
        predict_df = pd.DataFrame(predict_cuts[0], columns=['predict'])
        psi_df = pd.merge(actual_df, predict_df,left_index=True, right_index=True)
        psi_df['actual_rate'] = (psi_df['actual'] + 1) / psi_df['actual'].sum()
        psi_df['predict_rate'] = (psi_df['predict'] + 1) / psi_df['predict'].sum()
        psi_df['psi'] = (psi_df['actual_rate'] - psi_df['predict_rate']) * np.log(psi_df['actual_rate']  / psi_df['predict_rate'])
        psi = psi_df['psi'].sum()
        return psi
    
    def cal_woe(self, df, col, target):
        regroup = df.groupby([col])[target].agg([('total', lambda r: r.count()),('bad',lambda r: r.sum())]) 
        regroup.reset_index(level=0, inplace=True) 
        N = sum(regroup['total']) 
        B = sum(regroup['bad'])
        regroup['good'] = regroup['total'] - regroup['bad'] 
        G = N-B
        if G == 0 or B == 0:
            return {"WOE": 0,'IV': 0}
        regroup['bad_pcnt'] = regroup['bad'].map(lambda x: (x + 1) * 1.0 / 8 if x == 0 else x * 1.0 / B) 
        regroup['good_pcnt'] = regroup['good'] .map(lambda x: (x + 1) * 1.0 / G if x == 0 else x * 1.e / G) 
        regroup['WOE'] = regroup.apply(lambda x: np.log(x.bad_pcnt * 1.0 / x.good_pcnt), axis=1) 
        WOE_dict = regroup[[col,'WOE']].set_index(col).to_dict(orient='index') 
        for k, v in WOE_dict.items():
            WOE_dict[k] = v['WOE']
        IV = regroup.apply(lambda x: (x.good_pcnt - x.bad_pcnt) * np.log(x.good_pcnt * 1.0 / x.bad_pcnt), axis=1) 
        IV = sum(IV)
        return {'WOE': WOE_dict,'IV': IV}
    
    def object_transform(self,data,data_oot,var,target):
        df = pd.crosstab(data[var],data[target])
        df['bad_rt'] = df.apply(lambda x:x[1] * 1.0 / x.sum(),axis=1)
        df.sort_values(by='bad_rt',inplace=True,ascending=False)
        df['br_encode'] = range(df.shape[0]) + 1
        data.loc[:,var] = data.loc[:,var].map(df['br_encode'])
        data_oot.loc[:,var] = data_oot.loc[:,var].map(df['br_encode'])
        return data[var],data_oot[var]
    
    def var_num_basebin(self,vardata,bin_pct):
        bin_sum = vardata.value_counts().sort_index()
        num_var_rt = bin_sum.cumsum() * 1.0 / bin_sum.sum()
        if num_var_rt.iloc[0]>=bin_pct:
            num_var_rt.iloc[0] = 0
        var_base = np.ceil(num_var_rt * 1.0 / bin_pct)
        bins = [vardata.min() - 1 ]
        for bin_id, idx in var_base.value_counts().sort_index().cumsum().iteritems():
            bins.append(var_base.index.tolist()[idx-1])
        return bins

    def cal_entropy(self,data,col,target):
        tot = data.shape[0]
        # sub_tot_rt = df.groupby([col])[target].agg([('0_rt', lambda r: (r.count()-r.sum()) / r.count() ),('1_rt',lambda r: r.sum() / r.count()),('tot_rt',lambda r: r.count()/tot)])
        sub_tot_rt = df.groupby([col])[target].agg({'0_rt': lambda r: (r.count()-r.sum()) / r.count() ,'1_rt':lambda r: r.sum() / r.count(),'tot_rt':lambda r: r.count()/tot})
        sub_tot_rt['entropy'] = sub_tot_rt.apply(lambda x: x['tot_rt'](-x['0_rt'] * np.log2(x['0_rt']) - x['1_rt'] * np.log2(x['1_rt'])),axis=1)
        entropy = sub_tot_rt['entropy'].sum()
        return entropy
    
    def base_info_output(self):
        his = []
        for feature in self.features:
            if self.data[feature].dtype == 'object':
                self.data[feature],self.data_oot[feature] = self.object_transform(self.data,self.data_oot,feature,self.target)

            null_pct = (self.data[feature]<0).sum() / self.data.shape[0]
            psi = self.calculate_psi(self.data[feature],self.data_oot[self.data_oot['sample'] == 'oot'][feature],self.n_bins)

            bins = self.var_num_basebin(self.data[feature],bin_pct=self.bin_pct)
            data_oot_tmp = self.data_oot[['sample',feature,self.target]]
            data_oot_tmp = pd.cut(data_oot_tmp[feature],bins=bins,labels=False)
            # 相关性 corr越大越好，说明训练集与测试集 各箱的坏客户占比趋势越一致
            corr_df = sdata_oot_tmp.groupby([feature,'sample'])[self.target].mean().unstack(level=1)
            corr = corr_df.corr(method='spearman').iloc[0,1].values
            corr_p = corr_df.corr(method='pearson').iloc[0,1].values

            # df = pd.crosstab(self.data[feature],self.data[self.target])
            iv_train = self.cal_woe(data_oot_tmp[data_oot_tmp['sample']!='oot'],feature,self.target)['IV']
            iv_oot = self.cal_woe(data_oot_tmp[data_oot_tmp['sample']=='oot'],feature,self.target)['IV']
            entropy = self.cal_entropy(data_oot_tmp[data_oot_tmp['sample']!='oot'],feature,self.target)

            try:
                x_temp = self.data.loc[:,[feature,self.target]] 
                x_temp.dropna(inplace=True)
                fpr, tpr, thresholds = roc_curve(x_temp[self.target],x_temp[feature],pos_label=1)
                roc_auc = auc(fpr, tpr)
                gini = abs(2*roc_auc-1)
            except:
                gini = np.nan

            max_bin_pct = (data_oot_tmp[data_oot_tmp['sample']=='oot'].groupby(feature).count() / data_oot_tmp[data_oot_tmp['sample']=='oot'].shape[0]).max()
            data_oot_tmp.replace({'sample':{'train':0,'oot':1}},inplace=True)
            stb_entropy = self.cal_entropy(data_oot_tmp,feature,'sample')
            his.append([feature,null_pct,max_bin_pct,iv_train,iv_oot,corr,corr_p,enropy,roc_auc,gini,stb_entropy,psi])
        his_df = pd.DataFrame(his,columns=['feature','null_pct','max_bin_pct','iv_train','iv_oot','corr','corr_p','entropy','roc_auc','gini','stb_entropy','psi'])
        return his_df
        
        
            
