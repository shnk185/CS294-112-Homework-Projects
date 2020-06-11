sym_list = ['0','+','-','.','[',']']
sym = dict()
name = ['b_0','b_1','g_0','g_1','r_0','r_1']
for names in name:
	with open('file_'+names+'.txt', 'r') as f:
		im = []
		ptr = 0
		for line in f:
			row = line.split(' ')[:-1]
			im_row = []
			for j,i in enumerate(row):
				if i not in sym.keys():
					sym[i] = sym_list[ptr]
					ptr+=1
				im_row.append(sym[i])
			im.append(im_row)
	with open('file_'+names+'out', 'w') as f:
		for row in im:
			for element in row:
				f.write(str(element))
			f.write('\n')
						
