from datetime import datetime

maintenant = datetime.now() 
today = maintenant.date()
timestamp = maintenant.strftime("%Y-%m-%d_%H:%M:%S")
readable_timestamp = maintenant.strftime("%A %d-%b-%Y at %H:%M:%S")