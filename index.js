import tf, { input } from '@tensorflow/tfjs';


async function  trainModel(inputXs, outputYs) {
        const model = tf.sequential()

        //primeira cadam da rede
        // entrada de 7 posicoes ( idade normalizada + 3 cores + 3 localizaoes) 
        // 80 neuironios  = aqui coloquei isso pq tem pouca base de treino
        // e consequentimente, amis processament ela vai usar 

        // a RelU age como um filtro:
        // e como se ela deixasse somente os dados interessantes seguirem viagem na rede 
        // se a informação chegou neste neuronio e positivo , passa para frente!
        // se for zero ou negativo pode jogar fora, nao vai servir para nada

        model.add(tf.layers.dense({ inputShape: [7], units: 80 , activation: 'relu'}))

        //saida : 3 neuronios
        // um para cada categoria 
        // activasion softmax noramliza a siada em probabilidades
        model.add(tf.layers.dense({units: 3,activation: 'softmax'}))

        // compilador moderno
        // optmizer adam (adaptive moment Estimation)
        // e um treinador pessial moderno para rede neurais:
        // ajusta os pesos de forma eficiente e inteligente 
        // aprender com historico de erros e acertos
        // model.compile({optimizer: 'adam'});
        // quanto maior a distante de previsoa de modelod  reposta correta 

        model.compile({ optimizer: 'adam', loss:'categoricalCrossentropy', metrics:['accuracy']});

        // treinamento do modelo 
        // verbose desabilita o log interno
        // epochs quantidade de vezes da lista
        // shuffle embaralha os dados para evitar vies 
        await model.fit(
            inputXs,
            outputYs,
            {
                verbose: 0,
                epochs: 100,
                shuffle: true,
                /*callbacks:{
                    onEpochEnd: (epoch, log) => console.log(
                        `Epoch: ${epoch}: loss = ${log.loss}`

                    )
                }*/
            }
        )
        return model
}

async function predict(model, pessoa) {
    //transforma  o arry js para p tensor
    const tfInput = tf.tensor2d(pessoa)

    // fazer o vetor de 3  probabilidade 
    const pred = model.predict(tfInput)
    const predArray = await pred.array()
    return predArray[0].map((prob,index)=>({prob, index}))
}

 const tensorPessoasNormalizada = [
 [0.33, 1, 0, 0, 1, 0, 0], //Erick
 [0, 0, 1, 0, 0, 1, 0], // Ana
 [1, 0, 0, 1, 0, 0, 1] // Carlos
 ]

 const labelsNomes = ["premium","medium","basic"];
 const tensorLabels = [
    [1, 0, 0], // primium - Erik
    [0, 1, 0], // medium - Ana
    [0, 0, 1] // basic - Carlos
 ]

 const inputXs = tf.tensor2d(tensorPessoasNormalizada);
 const outputYs = tf.tensor2d(tensorLabels);
 

 //inputXs.print();
 //outputYs.print();

 const model = await trainModel(inputXs, outputYs)

 const pessoa = {nome: 'ze', idade: 28 , cor: 'verde', localizacao: "Curitiba"}
 // normalizando a idade da nvoa pessoa utilizando o mesmo padrao
 // exemplo : idade _min 25, idade_max = 40 entao (28 - 25) / (40 -25) =0.2
 const pessoaTensornormalizado =[
    [
        0.2, //idade noramlizada
        0,   // cor azul
        0,   // cor vermelha
        1,   // cpr verde
        1,   // localizacao  sao paulo  
        0,   // localizacao  rio   
        0,   // localizacao  curitiba

    ]
 ]
  const predctions = await predict(model, tensorPessoasNormalizada)
  const results = predctions.sort((a,b) => b.prob - a.prob)
                            .map(p => `${labelsNomes[p.index]} (${(p.prob *100).toFixed(2)}%)`)
                            .join('\n')
                            
                            console.log(results)
