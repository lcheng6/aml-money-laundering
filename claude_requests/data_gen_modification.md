looking over the result of  [generate_aml_data.py](../generate_aml_data.py)
I'm not seeing many related party transactions. Can you make sure to create more 
connected transactions for risk score propagation, such as the one listed here in 
"Scenario 3 -- Risk score propagation"
https://www.databricks.com/blog/2021/07/16/aml-solutions-at-scale-using-databricks-lakehouse-platform.html?itm_source=www&itm_category=solutions&itm_page=aml-and-kyc-compliance&itm_location=body&itm_component=general-asset-card&itm_offer=aml-solutions-at-scale-using-databricks-lakehouse-platform.html

Basically I need more transactions between customers. 

In addition, I need only a few fraction of users to start with maximum risk score, all other could have their risk score set to minimum

the data generation routine in [generate_aml_data.py](../generate_aml_data.py) doesn't generate synthetic identities.  
Could you modify it to create synthetic identities similar to what's described in "Scenario 1 -- Synthetic identities"
https://www.databricks.com/blog/2021/07/16/aml-solutions-at-scale-using-databricks-lakehouse-platform.html?itm_source=www&itm_category=solutions&itm_page=aml-and-kyc-compliance&itm_location=body&itm_component=general-asset-card&itm_offer=aml-solutions-at-scale-using-databricks-lakehouse-platform.html
Basically synthetic identities are different email addresses, physical addresses, and phone numbers linked to the same 
personal identity.  And these synthetic identities make transactions, while trying to mask the linkage to their real personal identity


I don't think I made it clear what a synthetic entity is, it's different Person entities that share the 
same email, address, or phone number, but have different names.  For example, it's as if Lisa (a person), creates
multiple phone numbers, use these phone numbers to make transactions for different synthetic person under 
different names (Jackie, Jacky, Jeanie, etc) to evade financial surveillance.  