import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Effects
import "."

// Google-Photos-style: faces the engine grouped by itself, waiting for a name.
Item {
    id: page
    signal openPerson(int ident)
    readonly property var st: backend.stats

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Unknown People"
        subtitle: "Faces grouped automatically. Add a name to start recognising them."
    }

    GridView {
        id: grid
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: footer.top
        anchors.leftMargin: 14
        anchors.rightMargin: 6
        clip: true
        model: backend.unknown
        readonly property int cols: Math.max(1, Math.floor(width / 188))
        cellWidth: Math.floor(width / cols)
        cellHeight: 250
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }
        add: Transition {
            NumberAnimation { property: "opacity"; from: 0; to: 1; duration: Theme.normal }
            NumberAnimation { property: "scale"; from: 0.85; to: 1; duration: Theme.slow; easing.type: Easing.OutBack }
        }
        remove: Transition {
            NumberAnimation { property: "opacity"; to: 0; duration: 180 }
            NumberAnimation { property: "scale"; to: 0.85; duration: 180 }
        }
        displaced: Transition { NumberAnimation { properties: "x,y"; duration: Theme.normal; easing.type: Easing.OutCubic } }

        header: Column {
            width: grid.width - 8
            spacing: 10
            visible: backend.suggestions.count > 0
            height: visible ? implicitHeight + 14 : 0
            Text {
                leftPadding: 8
                text: "Same person?"
                font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                color: Theme.text
            }
            ListView {
                id: sugg
                width: parent.width
                height: 128
                orientation: ListView.Horizontal
                spacing: 12
                leftMargin: 8
                clip: true
                model: backend.suggestions
                add: Transition { NumberAnimation { property: "opacity"; from: 0; to: 1; duration: Theme.normal } }
                remove: Transition { NumberAnimation { property: "opacity"; to: 0; duration: 160 } }
                delegate: SuggestionCard { m: model }
            }
        }

        delegate: Item {
            width: grid.cellWidth
            height: grid.cellHeight
            PersonCard {
                id: card
                anchors.centerIn: parent
                width: parent.width - 16
                height: parent.height - 16
                name: model.name
                showName: false
                avatar: model.avatar
                tint: model.color
                line1: model.faces + " faces"
                line2: ""
                onClicked: page.openPerson(model.key)
                MacButton {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "Add a name"
                    kind: "secondary"
                    small: true
                    onClicked: { namer.ident = model.key; namer.subjectKey = 0; namer.open() }
                }
            }
            MacButton {   // hide (not a person / don't care)
                anchors.top: parent.top
                anchors.right: parent.right
                anchors.margins: 16
                kind: "ghost"
                icon: "hide"
                small: true
                opacity: card.hovered || hovered ? 1 : 0
                property bool hovered: hh.hovered
                HoverHandler { id: hh }
                Behavior on opacity { NumberAnimation { duration: Theme.fast } }
                onClicked: backend.hideIdentity(model.key)
            }
        }
    }

    EmptyState {
        anchors.centerIn: grid
        visible: backend.unknown.count === 0 && backend.suggestions.count === 0
        icon: "unknown"
        title: "No unknown people"
        text: "When someone the engine doesn't recognise is seen clearly a few times, their faces are grouped here so you can name them."
    }

    Item {
        id: footer
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: (st.pendingFaces || 0) > 0 ? 44 : 0
        clip: true
        Behavior on height { NumberAnimation { duration: Theme.normal } }
        Row {
            anchors.centerIn: parent
            spacing: 10
            Spinner { width: 14; height: 14; anchors.verticalCenter: parent.verticalCenter }
            Text {
                text: "Still grouping " + (st.pendingFaces || 0) + ((st.pendingFaces || 0) === 1 ? " face" : " faces")
                      + " from " + (st.pendingPeople || 0) + ((st.pendingPeople || 0) === 1 ? " sighting" : " sightings") + "…"
                font.family: Theme.font; font.pixelSize: 12
                color: Theme.secondary
                anchors.verticalCenter: parent.verticalCenter
            }
        }
    }

    NamePopup { id: namer }
}
